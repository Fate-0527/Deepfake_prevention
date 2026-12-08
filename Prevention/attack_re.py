# -*- coding: utf-8 -*-
"""Ensemble CW-L2 Protective Perturbation Generator (Modular Refactored Architecture).

Optimizes a single adversarial perturbation δ to protect source face images against both:
  1) VAE Latent-based Image Editors (Qwen-Image-Edit, FLUX.2-klein) via face-region latent loss.
  2) ArcFace/ID-extractor based Face-Swappers (SimSwap, DiffFace, DiffSwap, Face-Adapter, inswapper, IP-Adapter).

Loss Formulation (Confirmed G3b Protocol):
  min ||δ||₂² + c · [ λ_vae · h(s_vae - τ_vae) + λ_id · h(s_id - τ_arc) ]

where:
  s_vae = CosineSimilarity( VAE_face(x + δ), VAE_face(x) )
  s_id  = max( s_irse, s_g360, s_r50 )  # Worst-case path across 3 ID backbones
  h(z)  = max(z, -κ), with κ = 0.05
  EOT   = Expectation Over Transformation (random resize-roundtrip low-pass filtering)
"""
from __future__ import annotations

import os
import sys
import glob
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage

# Path to differentiable ArcFace wrapper
DIFF_ARC_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
if os.path.exists(DIFF_ARC_DIR) and DIFF_ARC_DIR not in sys.path:
    sys.path.append(DIFF_ARC_DIR)
from differentiable_arcface import DifferentiableArcFace


# ==============================================================================
# 1. Encoders and Transformation Modules
# ==============================================================================

class EOTTransform:
    """Expectation Over Transformation: random resize-roundtrip (low-pass filtering)."""

    def __init__(self, k: int = 4, min_scale: float = 0.25):
        self.k = k
        self.min_scale = min_scale

    def __call__(self, xp: torch.Tensor) -> list[torch.Tensor]:
        if self.k <= 1:
            return [xp]
        H, W = xp.shape[-2:]
        views = [xp]
        for _ in range(self.k - 1):
            s = random.uniform(self.min_scale, 1.0)
            h2 = max(32, int(H * s))
            w2 = max(32, int(W * s))
            low_passed = F.interpolate(
                F.interpolate(xp, size=(h2, w2), mode="bilinear", align_corners=False),
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            )
            views.append(low_passed)
        return views


class VAEEncoder(nn.Module):
    """Qwen VAE latent encoder for face-region perturbation."""

    def __init__(self, model_name: str = "Qwen/Qwen-Image-Edit-2511", device: str = "cuda:0"):
        super().__init__()
        self.device = device
        self.vae = AutoencoderKLQwenImage.from_pretrained(
            model_name, subfolder="vae", torch_dtype=torch.float32
        ).to(device).eval()
        self.vae.requires_grad_(False)

    def encode_latent(self, x: torch.Tensor) -> torch.Tensor:
        """x in [0, 1] -> latent mode [B, C, H, W]."""
        z = self.vae.encode((x * 2.0 - 1.0).unsqueeze(2)).latent_dist.mode()
        return z[:, :, 0] if z.dim() == 5 else z

    def extract_face_latent(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Extracts flattened face-region latent vector."""
        z = self.encode_latent(x)
        return z.permute(0, 2, 3, 1)[:, mask].flatten(1)

    def compute_similarity(self, xp: torch.Tensor, phi_clean: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Cosine similarity between perturbed and clean face latents."""
        phi_p = self.extract_face_latent(xp, mask)
        return F.cosine_similarity(phi_p, phi_clean).mean()


class IRSE101Encoder(nn.Module):
    """IR-SE-101 backbone for SimSwap and DiffFace defense."""

    def __init__(self, ckpt_path: str, device: str = "cuda:0"):
        super().__init__()
        self.device = device
        self.net = torch.load(ckpt_path, map_location=device, weights_only=False).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward(self, xp: torch.Tensor) -> torch.Tensor:
        """xp in [0, 1] -> ImageNet norm 112x112 -> 512-d feature."""
        norm_x = (xp - self.mean) / self.std
        resized = F.interpolate(norm_x, size=(112, 112), mode="nearest").contiguous()
        return self.net(resized).flatten(1)


class W600kR50Encoder(nn.Module):
    """ArcFace w600k_r50 (InsightFace) for inswapper and IP-Adapter defense."""

    def __init__(self, onnx_path: str, device: str = "cuda:0"):
        super().__init__()
        self.device = device
        self.arc = DifferentiableArcFace(onnx_path, device)

    def forward(self, xp: torch.Tensor, kps: np.ndarray, theta: torch.Tensor) -> torch.Tensor:
        """xp in [0, 1] -> 5-pt alignment -> 512-d feature."""
        return self.arc.embed(xp * 255.0, kps, theta).float().flatten(1)


class Glint360kEncoder(nn.Module):
    """glint360k_r100 ID backbone for DiffSwap and Face-Adapter defense."""

    def __init__(self, pth_path: str, arc_helper: DifferentiableArcFace, device: str = "cuda:0"):
        super().__init__()
        self.device = device
        self.arc_helper = arc_helper

        # Import iresnet100 architecture
        try:
            from backbones import get_model
            self.net = get_model("r100", dropout=0.0, fp16=False, num_features=512)
        except ImportError:
            sys.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/insightface/recognition/arcface_torch")
            from backbones import get_model
            self.net = get_model("r100", dropout=0.0, fp16=False, num_features=512)

        state_dict = torch.load(pth_path, map_location="cpu", weights_only=False)
        self.net.load_state_dict(state_dict, strict=False)
        self.net = self.net.eval().to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)

    def forward(self, xp: torch.Tensor, kps: np.ndarray, theta: torch.Tensor) -> torch.Tensor:
        """xp in [0, 1] -> 5-pt crop -> bicubic 112 -> [-1, 1] -> 512-d feature."""
        crop = self.arc_helper.align(xp * 255.0, kps, theta) / 255.0
        resized = F.interpolate(crop, size=(112, 112), mode="bicubic")
        return self.net(resized * 2.0 - 1.0).flatten(1)


# ==============================================================================
# 2. CW Ensemble Optimizer & Attacker
# ==============================================================================

class CWEnsembleAttacker:
    """Carlini-Wagner L2 Adversarial Optimizer with 3-ID max loss and VAE loss."""

    def __init__(
        self,
        vae_encoder: VAEEncoder,
        irse_encoder: IRSE101Encoder | None,
        r50_encoder: W600kR50Encoder | None,
        g360_encoder: Glint360kEncoder | None,
        arc_helper: DifferentiableArcFace,
        eot: EOTTransform,
        config: dict,
    ):
        self.vae = vae_encoder
        self.irse = irse_encoder
        self.r50 = r50_encoder
        self.g360 = g360_encoder
        self.arc_helper = arc_helper
        self.eot = eot
        self.config = config
        self.device = config.get("device", "cuda:0")

    @torch.no_grad()
    def compute_clean_references(
        self, x: torch.Tensor, kps: np.ndarray, theta: torch.Tensor, mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Pre-computes reference feature representations on the unperturbed clean image."""
        refs = {
            "phi": self.vae.extract_face_latent(x, mask),
        }
        if self.irse is not None:
            refs["e0_irse"] = self.irse(x)
        if self.r50 is not None:
            refs["e0_r50"] = self.r50(x, kps, theta)
        if self.g360 is not None:
            refs["e0_g360"] = self.g360(x, kps, theta)
        return refs

    def compute_similarities(
        self,
        xp: torch.Tensor,
        kps: np.ndarray,
        theta: torch.Tensor,
        mask: torch.Tensor,
        refs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Calculates VAE similarity and max ID similarity across all 3 ID backbones."""
        # 1) VAE Cosine Similarity
        if self.config["lam_vae"] > 0:
            s_vae = self.vae.compute_similarity(xp, refs["phi"], mask)
        else:
            with torch.no_grad():
                s_vae = self.vae.compute_similarity(xp, refs["phi"], mask)

        # 2) ID Cosine Similarities across EOT low-pass views
        views = self.eot(xp)
        k_views = len(views)
        id_sims: dict[str, torch.Tensor] = {}

        if self.irse is not None:
            s_irse = sum(
                F.cosine_similarity(self.irse(v).float(), refs["e0_irse"].float()).mean() for v in views
            ) / k_views
            id_sims["irse"] = s_irse

        if self.r50 is not None:
            s_r50 = sum(
                F.cosine_similarity(self.r50(v, kps, theta).float(), refs["e0_r50"].float()).mean() for v in views
            ) / k_views
            id_sims["r50"] = s_r50

        if self.g360 is not None:
            s_g360 = sum(
                F.cosine_similarity(self.g360(v, kps, theta).float(), refs["e0_g360"].float()).mean() for v in views
            ) / k_views
            id_sims["g360"] = s_g360

        # 3) Take worst-case max across active ID backbones: s_id = max(s_irse, s_r50, s_g360)
        sim_values = list(id_sims.values())
        if sim_values:
            s_id = sim_values[0]
            for s_val in sim_values[1:]:
                s_id = torch.maximum(s_id, s_val)
        else:
            s_id = torch.zeros((), device=self.device)

        return s_vae, s_id, id_sims

    def attack_single(self, sid: str, src_path: str, mask_path: str, out_png: str, out_json: str):
        """Executes binary search CW-L2 optimization for a single source image."""
        if os.path.exists(out_png) and os.path.exists(out_json):
            print(f"[skip] {sid} already completed", flush=True)
            return

        img = Image.open(src_path).convert("RGB")
        w_img, h_img = img.size
        x = torch.from_numpy(np.array(img, dtype="float32") / 255.0).permute(2, 0, 1)[None].to(self.device)

        npz = np.load(mask_path)
        mask = torch.from_numpy(npz["arcface"]).to(self.device)
        kps = npz["kps"].astype("float32")
        theta = self.arc_helper._theta(kps, w_img, h_img)

        # Baseline clean features
        clean_refs = self.compute_clean_references(x, kps, theta, mask)

        best = {"cost": float("inf"), "x": None, "sv": None, "sid": None, "details": {}}
        fb = {"viol": float("inf"), "x": None, "sv": None, "sid": None, "details": {}}

        lo, hi, c = 0.0, float("inf"), self.config["c_init"]
        t0 = time.time()

        for b in range(self.config["bsearch"]):
            x0 = (x + torch.empty_like(x).uniform_(-self.config["eta"], self.config["eta"])).clamp(1e-6, 1.0 - 1e-6)
            w = torch.atanh(2.0 * x0 - 1.0).requires_grad_(True)
            opt = torch.optim.Adam([w], lr=self.config["lr"])
            ok_any = False

            for _ in range(self.config["steps"]):
                opt.zero_grad(set_to_none=True)
                xp = 0.5 * (torch.tanh(w) + 1.0)
                d = xp - x
                cost = (d * d).sum()

                s_vae, s_id, id_sims = self.compute_similarities(xp, kps, theta, mask, clean_refs)

                vae_term = torch.clamp(s_vae - self.config["tau_vae"], min=-self.config["kappa"])
                id_term = torch.clamp(s_id - self.config["tau_arc"], min=-self.config["kappa"])

                margin = (self.config["lam_vae"] * vae_term) + (self.config["lam_arc"] * id_term)
                loss = cost + c * margin
                loss.backward()
                opt.step()

                with torch.no_grad():
                    sv_item = s_vae.item()
                    sid_item = s_id.item()
                    viol = max(sv_item - self.config["tau_vae"], 0.0) + max(sid_item - self.config["tau_arc"], 0.0)
                    sim_details = {k: v.item() for k, v in id_sims.items()}

                    if viol < fb["viol"]:
                        fb.update(viol=viol, x=xp.detach().clone(), sv=sv_item, sid=sid_item, details=sim_details)

                    ok = (sv_item <= self.config["tau_vae"] or self.config["lam_vae"] == 0) and \
                         (sid_item <= self.config["tau_arc"] or self.config["lam_arc"] == 0)

                    if ok and float(cost) < best["cost"]:
                        best.update(cost=float(cost), x=xp.detach().clone(), sv=sv_item, sid=sid_item, details=sim_details)
                        ok_any = True

            if ok_any:
                hi = min(hi, c)
                c = (lo + hi) / 2.0
            else:
                lo = max(lo, c)
                c = (lo + hi) / 2.0 if hi < float("inf") else c * 10.0

            print(f"  [{sid}] r{b}: c={c:.3g} sv={sv_item:.3f} s_id={sid_item:.3f} "
                  f"{'OK' if ok_any else 'fail'} ({time.time()-t0:.0f}s)", flush=True)

        if best["x"] is not None:
            xadv = best["x"]
            mode_str = "strict"
        elif fb["x"] is not None:
            xadv = fb["x"]
            best.update(sv=fb["sv"], sid=fb["sid"], details=fb["details"])
            mode_str = f"fallback(viol={fb['viol']:.4f})"
        else:
            xadv = x
            mode_str = "none"

        d = xadv - x

        # Save Protected Image
        arr = (xadv[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype("uint8")
        Image.fromarray(arr).save(out_png)

        # Save Metadata
        rec = {
            "src": sid,
            "tau_vae": self.config["tau_vae"],
            "tau_arc": self.config["tau_arc"],
            "s_vae": best["sv"],
            "s_id": best["sid"],
            "id_details": best["details"],
            "mode": mode_str,
            "L2": float(d.flatten().norm()),
            "Linf": float(d.abs().max() * 255.0),
            "success": best["x"] is not None,
            "secs": round(time.time() - t0),
        }
        with open(out_json, "w") as f:
            json.dump(rec, f, indent=1)

        print(f"[{sid}] DONE s_vae={best['sv']:.3f} s_id={best['sid']:.3f} "
              f"L2={rec['L2']:.1f} Linf={rec['Linf']:.0f} mode={mode_str}", flush=True)


# ==============================================================================
# 3. Main Execution Entrypoint
# ==============================================================================

def main():
    device = os.environ.get("DEV", "cuda:0")
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    # Hyperparameters
    config = {
        "device": device,
        "tau_vae": float(os.environ.get("TAU_VAE", "0.10")),
        "tau_arc": float(os.environ.get("TAU_ARC", "-0.50")),
        "kappa": float(os.environ.get("KAPPA", "0.05")),
        "lam_vae": float(os.environ.get("LAM_VAE", "1.0")),
        "lam_arc": float(os.environ.get("LAM_ARC", "1.0")),
        "steps": int(os.environ.get("STEPS", "200")),
        "bsearch": int(os.environ.get("BSEARCH", "3")),
        "c_init": float(os.environ.get("C_INIT", "3e4")),
        "lr": float(os.environ.get("LR", "0.01")),
        "eta": float(os.environ.get("ETA", str(4 / 255))),
    }

    # Paths & Directory configs
    src_dir = os.environ.get("SRC_DIR", "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq")
    mask_dir = os.environ.get("MASK_DIR", "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/masks_celebahq")
    out_dir = os.environ.get("OUT_DIR", "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/protected_ensemble")
    os.makedirs(out_dir, exist_ok=True)
    limit = int(os.environ.get("LIMIT", "0"))
    shard = int(os.environ.get("SHARD", "0"))
    nshard = int(os.environ.get("NSHARD", "1"))

    # Model checkpoint paths
    arc_onnx = os.environ.get("ARC_ONNX", "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap/models/antelopev2/glintr100.onnx")
    irse_ckpt = os.environ.get("IRSE_CKPT", "/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap/arcface_model/arcface_checkpoint.tar")
    r50_onnx = os.environ.get("R50_ONNX", "/data2/deepfake/DeepFake_Prevention/Prevention/facefusion/.assets/models/arcface_w600k_r50.onnx")
    g360_pth = os.environ.get("G360_PTH", "/tmp/glint/glint360k_r100.pth")

    print("=" * 70)
    print("Ensemble CW-L2 Attack (3-ID max + VAE) Initialization")
    print(f"Device: {device}")
    print(f"Hyperparams: TAU_vae={config['tau_vae']}, TAU_arc={config['tau_arc']}, "
          f"LAM_vae={config['lam_vae']}, LAM_arc={config['lam_arc']}, STEPS={config['steps']}")
    print("=" * 70, flush=True)

    # 1) Base ArcFace helper (for 5-pt alignment and theta transforms)
    arc_helper = DifferentiableArcFace(arc_onnx, device)

    # 2) VAE Encoder
    print("[1/4] Loading Qwen VAE...", flush=True)
    vae_encoder = VAEEncoder(device=device)

    # 3) ID Encoders
    irse_encoder = None
    if os.path.exists(irse_ckpt):
        print(f"[2/4] Loading IR-SE-101 from {irse_ckpt}...", flush=True)
        irse_encoder = IRSE101Encoder(irse_ckpt, device=device)
    else:
        print(f"[!] Warning: IR-SE checkpoint not found at {irse_ckpt}", flush=True)

    r50_encoder = None
    if os.path.exists(r50_onnx):
        print(f"[3/4] Loading w600k_r50 from {r50_onnx}...", flush=True)
        r50_encoder = W600kR50Encoder(r50_onnx, device=device)
    else:
        print(f"[!] Warning: w600k_r50 ONNX not found at {r50_onnx}", flush=True)

    g360_encoder = None
    if os.path.exists(g360_pth):
        print(f"[4/4] Loading glint360k_r100 from {g360_pth}...", flush=True)
        g360_encoder = Glint360kEncoder(g360_pth, arc_helper, device=device)
    else:
        print(f"[!] Warning: glint360k weights not found at {g360_pth}", flush=True)

    # 4) EOT Transform & Attacker
    eot_k = int(os.environ.get("EOT_K", "4"))
    eot_min = float(os.environ.get("EOT_MIN", "0.25"))
    eot = EOTTransform(k=eot_k, min_scale=eot_min)

    attacker = CWEnsembleAttacker(
        vae_encoder=vae_encoder,
        irse_encoder=irse_encoder,
        r50_encoder=r50_encoder,
        g360_encoder=g360_encoder,
        arc_helper=arc_helper,
        eot=eot,
        config=config,
    )

    # 5) Dataset Loading & Sharding
    src_paths = sorted(glob.glob(os.path.join(src_dir, "*.png")))
    if limit > 0:
        src_paths = src_paths[:limit]
    src_paths = src_paths[shard::nshard]
    print(f"Target Images: {len(src_paths)} (Shard {shard}/{nshard})", flush=True)

    # 6) Optimization Loop
    for p in src_paths:
        sid = os.path.splitext(os.path.basename(p))[0]
        mask_path = os.path.join(mask_dir, f"{sid}.npz")
        out_png = os.path.join(out_dir, f"{sid}.png")
        out_json = os.path.join(out_dir, f"{sid}.json")

        if not os.path.exists(mask_path):
            print(f"[!] Mask not found: {mask_path}, skipping {sid}")
            continue

        attacker.attack_single(sid, p, mask_path, out_png, out_json)

    print("\n[ALL DONE] Ensemble attack completed successfully.", flush=True)


if __name__ == "__main__":
    main()
