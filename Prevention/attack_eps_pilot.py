# -*- coding: utf-8 -*-
"""Bounded CW attack with a settable Linf budget - 예산 민감도 파일럿용.

attack_celebahq_test2824_cw8.py 의 복제본에 두 인자를 추가한 것이다. 원본은
워크스틸 데몬이 실행 경로로 쓰고 있어 건드리지 않는다.
  --eps        Linf 예산 (/255 단위, 기본 8.0 = 원본과 동일)
  --sids_file  처리할 sid 목록 파일 (한 줄에 하나). 주면 샤딩 대신 이 목록만.

Ensemble of:
  - Qwen-Image-Edit-2511 VAE (tau_vae = 0.10)
  - ArcFace IRSE-101 + WebFace600K IR-50 (w600k_r50) (tau_id = -0.50)
Optimization:
  - delta = (eps/255.0) * tanh(w)
  - Adam(lr=0.01), 200 steps
  - Minimum constraint violation tracking with fallback
Supports sharding across GPUs via --shard and --num_shards.
"""

import os, sys, math, time, json, argparse, glob
import numpy as np
from PIL import Image
import cv2
from skimage import transform as trans

import torch
import torch.nn as nn
import torch.nn.functional as F

# # Add InstantID and SimSwap paths dynamically
for p in [
    "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap",
    "/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap",
    "/home/deepfake/Proactive_Defense/InstantID-faceswap",
    "/home/deepfake/Proactive_Defense/SimSwap",
]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from differentiable_arcface import DifferentiableArcFace
from diffusers import AutoencoderKLQwenImage
from insightface.app import FaceAnalysis

def find_first_existing(paths, desc="path"):
    for p in paths:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not find any existing path for {desc} among {paths}")

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

def arcface_mask(kps, Lh, Lw):
    tf = trans.SimilarityTransform()
    tf.estimate(kps.astype(np.float32), ARCFACE_DST)
    Minv = np.linalg.inv(tf.params)
    t = np.linspace(0, 2 * np.pi, 240)
    tpl = np.stack([56 + 52 * np.cos(t), 60 + 60 * np.sin(t)], 1).astype(np.float32)
    poly = (Minv @ np.concatenate([tpl, np.ones((len(tpl), 1), np.float32)], 1).T).T[:, :2]
    poly_latent = (poly / 8.0).astype(np.int32)
    mask = np.zeros((Lh, Lw), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_latent], 1)
    return mask.astype(bool)

def parse_test_files(mapping_path):
    with open(mapping_path) as f:
        lines = f.readlines()[1:]
    test_files = []
    for l in lines:
        parts = l.split()
        if len(parts) >= 3:
            idx = int(parts[0])
            orig = int(parts[1]) + 1
            if orig >= 182638:
                test_files.append(f"img{idx:08d}")
    return sorted(test_files)

def get_face_landmarks(app, bgr):
    # Try det_sizes (512, 640, 1024) to ensure robust detection
    H, W = bgr.shape[:2]
    for dsize in [(512, 512), (640, 640), (1024, 1024)]:
        app.det_model.det_size = dsize
        faces = app.get(bgr)
        if len(faces) > 0:
            faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)
            kps = faces[0].kps.astype(np.float32)
            det_score = float(faces[0].det_score) if hasattr(faces[0], "det_score") else 1.0
            return kps, det_score

    # Fallback to center prior
    default_kps = np.array([
        [W * 0.35, H * 0.45],
        [W * 0.65, H * 0.45],
        [W * 0.50, H * 0.60],
        [W * 0.40, H * 0.75],
        [W * 0.60, H * 0.75]
    ], dtype=np.float32)
    return default_kps, 0.0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--tau_vae", type=float, default=0.10)
    parser.add_argument("--tau_id", type=float, default=-0.50)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--mapping_path", type=str, default=None)
    parser.add_argument("--src_img_dir", type=str, default=None)
    parser.add_argument("--irse_ckpt", type=str, default=None)
    parser.add_argument("--r50_onnx", type=str, default=None)
    parser.add_argument("--antelope_root", type=str, default=None)
    parser.add_argument("--eps", type=float, default=8.0,
                        help="Linf budget in /255 units (default 8.0 = 원본과 동일)")
    parser.add_argument("--sids_file", type=str, default=None,
                        help="처리할 sid 목록 파일. 주면 샤딩을 건너뛴다.")
    parser.add_argument("--reverse", action="store_true", help="Process image list in reverse order")
    args = parser.parse_args()

    dev = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    if args.out_dir is None:
        if os.path.exists("/data2/deepfake"):
            args.out_dir = "/data2/deepfake/fsbench/prot/celebahq_test2824_cw8"
        else:
            args.out_dir = "/home/deepfake/fsbench/prot/celebahq_test2824_cw8"
    os.makedirs(args.out_dir, exist_ok=True)

    mapping_path = args.mapping_path or find_first_existing([
        "/data2/FaceDataset/CelebA_HQ/CelebA-HQ-to-CelebA-mapping.txt",
        "/data1/CelebA_HQ/CelebA-HQ-to-CelebA-mapping.txt",
    ], "mapping_path")

    src_img_dir = args.src_img_dir or find_first_existing([
        "/data2/FaceDataset/CelebA_HQ/1024",
        "/data1/CelebA_HQ/1024",
    ], "src_img_dir")

    irse_ckpt = args.irse_ckpt or find_first_existing([
        "/data2/deepfake/irse101.tar",
        "/tmp/irse101.tar",
    ], "irse_ckpt")

    r50_onnx = args.r50_onnx or find_first_existing([
        "/data2/deepfake/arcface_w600k_r50.onnx",
        "/tmp/arcface_w600k_r50.onnx",
    ], "r50_onnx")

    antelope_root = args.antelope_root or find_first_existing([
        "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap",
        "/home/deepfake/Proactive_Defense/InstantID-faceswap",
    ], "antelope_root")

    if args.sids_file:
        with open(args.sids_file) as f:
            all_test_sids = [l.strip() for l in f if l.strip()]
        print(f"[GPU {args.gpu}] sid 목록 {len(all_test_sids)}개를 {args.sids_file} 에서 읽음", flush=True)
    else:
        all_test_sids = parse_test_files(mapping_path)

    # Sharding (sids_file 을 주면 목록 전체를 그대로 쓴다)
    shard_sids = (all_test_sids if args.sids_file
                  else all_test_sids[args.shard::args.num_shards])
    if args.reverse:
        shard_sids = shard_sids[::-1]
    if args.limit > 0:
        shard_sids = shard_sids[:args.limit]

    print(f"[GPU {args.gpu}] Shard {args.shard}/{args.num_shards} (reverse={args.reverse}): Total {len(shard_sids)} images to process.", flush=True)

    # 1. Load VAE
    print(f"[GPU {args.gpu}] Loading Qwen VAE...", flush=True)
    vae = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    vae.requires_grad_(False)

    # 2. Load IRSE-101
    print(f"[GPU {args.gpu}] Loading IRSE-101 from {irse_ckpt}...", flush=True)
    irse = torch.load(irse_ckpt, map_location=dev, weights_only=False).eval()
    irse.requires_grad_(False)
    _IMN_M = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    _IMN_S = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def irse_embed(xp):
        # FaceShield / SimSwap preprocessing: ImageNet normalize -> nearest 112
        return irse(F.interpolate((xp - _IMN_M) / _IMN_S, size=(112, 112), mode="nearest").contiguous()).flatten(1)

    # 3. Load w600k_r50
    print(f"[GPU {args.gpu}] Loading w600k_r50 from {r50_onnx}...", flush=True)
    r50 = DifferentiableArcFace(r50_onnx, dev)

    # 4. Face detector for clean images
    app = FaceAnalysis(name="antelopev2", root=antelope_root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(512, 512))
    app.det_model.det_thresh = 0.05

    def venc(t):
        return vae.encode((t * 2.0 - 1.0).unsqueeze(2)).latent_dist.mode()

    processed_count = 0
    start_time = time.time()

    for idx, sid in enumerate(shard_sids):
        out_png = f"{args.out_dir}/{sid}.png"
        out_json = f"{args.out_dir}/{sid}.json"

        if os.path.exists(out_png) and os.path.exists(out_json):
            continue

        src_path = f"{src_img_dir}/{sid}.jpeg"
        if not os.path.exists(src_path):
            print(f"[GPU {args.gpu}] Missing file: {src_path}", flush=True)
            continue

        # Load clean image
        img = Image.open(src_path).convert("RGB")
        W, H = img.size
        im_bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        kps, det_score = get_face_landmarks(app, im_bgr)
        theta = r50._theta(kps, W, H)

        # 1024x1024 tensor [0, 1]
        x0 = torch.from_numpy(np.array(img, dtype="float32") / 255.0).permute(2, 0, 1)[None].to(dev)

        # Face mask for VAE latent (128x128)
        Lh, Lw = H // 8, W // 8
        m_face = torch.from_numpy(arcface_mask(kps, Lh, Lw)).to(dev)
        if m_face.sum() == 0:
            m_face = torch.ones((Lh, Lw), dtype=torch.bool, device=dev)

        # Extract clean targets
        with torch.no_grad():
            z0 = venc(x0).detach()
            phi = z0[:, :, 0].permute(0, 2, 3, 1)[:, m_face].flatten(1)
            e0_irse = irse_embed(x0).detach()
            e0_r50 = r50.embed(x0 * 255.0, kps, theta).detach()

        # Optimize bounded perturbation: delta = (eps/255) * tanh(w)
        # Initialize w ~ N(0, 0.255^2)
        w = (torch.randn_like(x0) * 0.255).requires_grad_(True)
        opt = torch.optim.Adam([w], lr=args.lr)

        best_viol = float("inf")
        best_cost = float("inf")
        best_x_adv = None
        best_stats = {}

        for step in range(args.steps):
            opt.zero_grad(set_to_none=True)
            delta = (args.eps / 255.0) * torch.tanh(w)
            x_adv = (x0 + delta).clamp(0.0, 1.0)

            # VAE cosine similarity on face region
            z_adv = venc(x_adv)
            phi_adv = z_adv[:, :, 0].permute(0, 2, 3, 1)[:, m_face].flatten(1)
            s_v = F.cosine_similarity(phi_adv, phi).mean()

            # ID cosine similarities
            s_i = F.cosine_similarity(irse_embed(x_adv).float(), e0_irse.float()).mean()
            s_r = F.cosine_similarity(r50.embed(x_adv * 255.0, kps, theta).float().flatten(1), e0_r50.float().flatten(1)).mean()
            s_id = torch.maximum(s_i, s_r)

            cost = delta.flatten().norm(p=2)
            h_vae = torch.clamp(s_v - args.tau_vae, min=-0.05)
            h_id = torch.clamp(s_id - args.tau_id, min=-0.05)
            loss = cost + 200.0 * (h_vae + h_id)

            loss.backward()
            opt.step()

            # Track best iterate
            cur_viol = max(float(s_v.item() - args.tau_vae), float(s_id.item() - args.tau_id), 0.0)
            cur_cost = float(cost.item())

            # Update best iterate: prefer lower constraint violation; if tied at 0, prefer lower L2 cost
            if (cur_viol < best_viol - 1e-5) or (abs(cur_viol - best_viol) <= 1e-5 and cur_cost < best_cost):
                best_viol = cur_viol
                best_cost = cur_cost
                best_x_adv = x_adv.detach().clone()
                best_stats = {
                    "step": step,
                    "viol": cur_viol,
                    "s_vae": float(s_v.item()),
                    "s_irse": float(s_i.item()),
                    "s_r50": float(s_r.item()),
                    "s_id": float(s_id.item()),
                    "L2": cur_cost
                }

        # Save protected image
        adv_np = (best_x_adv[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        clean_np = np.asarray(img)

        # Quality metrics
        linf = float(np.max(np.abs(clean_np.astype(float) - adv_np.astype(float))))
        mse = float(np.mean((clean_np.astype(float) - adv_np.astype(float)) ** 2))
        psnr = 10.0 * math.log10(255.0 ** 2 / max(mse, 1e-10))

        best_stats.update({
            "sid": sid,
            "Linf": linf,
            "PSNR": psnr,
            "det_score": det_score,
            "W": W,
            "H": H
        })

        # Atomic write image and json
        tmp_png = f"{out_png}.tmp.png"
        tmp_json = f"{out_json}.tmp.json"
        Image.fromarray(adv_np).save(tmp_png)
        with open(tmp_json, "w") as f:
            json.dump(best_stats, f, indent=2)
        os.replace(tmp_png, out_png)
        os.replace(tmp_json, out_json)

        processed_count += 1
        if processed_count % 10 == 0 or processed_count == len(shard_sids):
            elapsed = time.time() - start_time
            rate = elapsed / processed_count
            remain = (len(shard_sids) - (idx + 1)) * rate
            print(f"[GPU {args.gpu}] Processed {idx+1}/{len(shard_sids)} ({processed_count} done) | Linf={linf:.2f} PSNR={psnr:.2f}dB s_vae={best_stats['s_vae']:.3f} s_id={best_stats['s_id']:.3f} | {rate:.2f}s/img, ETA {remain/60:.1f}m", flush=True)

    print(f"[GPU {args.gpu}] Finished! Total processed: {processed_count} images.", flush=True)

if __name__ == "__main__":
    main()
