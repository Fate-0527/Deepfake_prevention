# -*- coding: utf-8 -*-
"""Fast Ablation Experiment Script for C&W Optimization Random Start ON vs OFF.
Evaluates:
- Step 1 Grad Norm (mean)
- Final s_arc_eot (mean)
- Target Tau Reachability (%)
- Protection PSNR / SSIM (mean)
- Final Swapped ISM - SimSwap / InstantID (mean)
"""
import os, sys, glob, json, time, math, random, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage

DEV = "cuda:0"
torch.cuda.set_device(0)

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
sys.path.append(f"{BASE_DIR}/Instant/InstantID-faceswap")
from differentiable_arcface import DifferentiableArcFace

ARC_ONNX = f"{BASE_DIR}/InstantID-faceswap/models/antelopev2/glintr100.onnx"
NETARC   = f"{BASE_DIR}/SimSwap/arcface_model/arcface_checkpoint.tar"

TAU_VAE = 0.10
TAU_ARC = -0.50
KAPPA   = 0.05
LAM_VAE = 0.25
LAM_ARC = 1.0
STEPS   = 200
BSEARCH = 2
C_INIT  = 3e4
LR      = 0.01
ETA     = 4/255
EOT_K   = 4
EOT_MIN = 0.25
JIT     = 1.5

vae = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae",
                                             torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
def venc(t): return vae.encode((t*2-1).unsqueeze(2)).latent_dist.mode()
def grid(z): return z[:, :, 0] if z.dim() == 5 else z

arc = DifferentiableArcFace(ARC_ONNX, DEV)
sys.path.insert(0, f"{BASE_DIR}/SimSwap")
netArc = torch.load(NETARC, map_location=DEV, weights_only=False).eval()
for p in netArc.parameters(): p.requires_grad_(False)
IMN_M = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
IMN_S = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

def align(xp, theta):
    g = F.affine_grid(theta, [xp.shape[0], 3, 112, 112], align_corners=False)
    return F.grid_sample(xp, g, mode="bilinear", padding_mode="border", align_corners=False)

def emb_glint(xp, theta):
    return arc.net(((align(xp, theta) * 255.) / 255. - 0.5) / 0.5).reshape(xp.shape[0], -1)

def emb_net(xp, theta):
    return netArc((align(xp, theta) - IMN_M) / IMN_S).flatten(1)

def eot_resize(xp):
    if EOT_K <= 1: return [xp]
    H, W = xp.shape[-2:]; outs = [xp]
    for _ in range(EOT_K - 1):
        s = random.uniform(EOT_MIN, 1.0); h2 = max(32, int(H*s)); w2 = max(32, int(W*s))
        outs.append(F.interpolate(F.interpolate(xp, size=(h2, w2), mode="bilinear", align_corners=False),
                                  size=(H, W), mode="bilinear", align_corners=False))
    return outs

BACKBONES = [('glint', emb_glint), ('net', emb_net)]

def calc_psnr(img1, img2):
    mse = float(((img1 - img2)**2).mean())
    if mse == 0: return 100.0
    return 20.0 * math.log10(1.0 / math.sqrt(mse))

def calc_ssim_tensor(t1, t2):
    C1 = 0.01 ** 2; C2 = 0.03 ** 2
    mu1 = F.avg_pool2d(t1, 11, stride=1, padding=5)
    mu2 = F.avg_pool2d(t2, 11, stride=1, padding=5)
    mu1_sq = mu1.pow(2); mu2_sq = mu2.pow(2); mu1_mu2 = mu1 * mu2
    sigma1_sq = F.avg_pool2d(t1 * t1, 11, stride=1, padding=5) - mu1_sq
    sigma2_sq = F.avg_pool2d(t2 * t2, 11, stride=1, padding=5) - mu2_sq
    sigma12 = F.avg_pool2d(t1 * t2, 11, stride=1, padding=5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim_map.mean().item())

def run_attack_sample(sid, use_random_start=True):
    src_png = f"{CS_DIR}/sources_celebahq/{sid}.png"
    src_jpg = f"{CS_DIR}/sources_celebahq/{sid}.jpg"
    src_path = src_png if os.path.exists(src_png) else src_jpg
    mask_path = f"{CS_DIR}/masks_celebahq/{sid}.npz"
    img = Image.open(src_path).convert("RGB"); W, H = img.size
    img_np = np.array(img, dtype="float32")/255.
    x = torch.from_numpy(img_np).permute(2, 0, 1)[None].to(DEV)
    npz = np.load(mask_path)
    lm = torch.from_numpy(npz["arcface"]).to(DEV); kps = npz["kps"].astype("float32")
    theta0 = arc._theta(kps, W, H)
    thetas = [theta0] + [arc._theta(kps + np.random.randn(*kps.shape).astype("float32")*JIT, W, H)
                         for _ in range(EOT_K - 1)]
    
    with torch.no_grad():
        phi = grid(venc(x)).permute(0, 2, 3, 1)[:, lm].flatten(1)
        e0 = {n: f(x, theta0).detach() for n, f in BACKBONES}

    def s_vae(xp):
        return F.cosine_similarity(grid(venc(xp)).permute(0, 2, 3, 1)[:, lm].flatten(1), phi).mean()

    def s_arc(xp):
        views = eot_resize(xp); tot = 0.; n = 0
        for k, t in enumerate(views):
            th = thetas[k % len(thetas)]
            for name, f in BACKBONES:
                tot = tot + F.cosine_similarity(f(t, th).float(), e0[name].float()).mean(); n += 1
        return tot / max(n, 1)

    best = {"cost": float("inf"), "x": None, "sv": None, "sa": None}
    fb = {"viol": float("inf"), "x": None, "sv": None, "sa": None}
    lo, hi, c = 0.0, float("inf"), C_INIT
    step1_grad_norm = None

    for b in range(BSEARCH):
        if use_random_start:
            # Condition B (Random Start ON / Ours, eta = 4/255)
            noise = torch.empty_like(x).uniform_(-ETA, ETA)
            x_init = torch.clamp(x + noise, 1e-6, 1 - 1e-6)
        else:
            # Condition A (Random Start OFF / Pure C&W)
            x_init = torch.clamp(x.clone(), 1e-6, 1 - 1e-6)

        w = torch.atanh(2 * x_init - 1).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=LR); ok_any = False

        for _st in range(STEPS):
            opt.zero_grad(set_to_none=True)
            xp = 0.5 * (torch.tanh(w) + 1); d = xp - x
            sv = s_vae(xp)
            sa = s_arc(xp)
            cost = (d * d).sum()
            margin = (LAM_VAE * torch.clamp(sv - TAU_VAE, min=-KAPPA)
                      + LAM_ARC * torch.clamp(sa - TAU_ARC, min=-KAPPA))
            total_loss = cost + c * margin
            total_loss.backward()

            if _st == 0 and step1_grad_norm is None:
                step1_grad_norm = float(w.grad.norm().item())

            opt.step()

            with torch.no_grad():
                viol = max(sv.item() - TAU_VAE, 0.) + max(sa.item() - TAU_ARC, 0.)
                if viol < fb["viol"]:
                    fb.update(viol=viol, x=xp.detach().clone(), sv=sv.item(), sa=sa.item())
                ok = (sv.item() <= TAU_VAE) and (sa.item() <= TAU_ARC)
                if ok and float(cost) < best["cost"]:
                    best.update(cost=float(cost), x=xp.detach().clone(), sv=sv.item(), sa=sa.item())
                    ok_any = True

        if ok_any: hi = min(hi, c); c = (lo + hi) / 2
        else: lo = max(lo, c); c = (lo + hi) / 2 if hi < float("inf") else c * 10

    if best["x"] is not None:
        xadv = best["x"]; is_success = True
    else:
        xadv = fb["x"]; is_success = False

    xadv_np = (xadv[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype("uint8")
    
    psnr_val = calc_psnr(img_np, xadv[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    ssim_val = calc_ssim_tensor(x, xadv)

    return {
        "sid": sid,
        "xadv_pil": Image.fromarray(xadv_np),
        "step1_grad_norm": step1_grad_norm,
        "s_arc_eot": best["sa"] if best["sa"] is not None else fb["sa"],
        "s_vae": best["sv"] if best["sv"] is not None else fb["sv"],
        "success": is_success,
        "psnr": psnr_val,
        "ssim": ssim_val
    }

SAMPLES = ['img00000001', 'img00000003', 'img00000004']

out_off_dir = "/tmp/ablation_rs/off"
out_on_dir  = "/tmp/ablation_rs/on"
os.makedirs(out_off_dir, exist_ok=True)
os.makedirs(out_on_dir, exist_ok=True)

meta = {"off": [], "on": []}

for sid in SAMPLES:
    print(f"--- Processing {sid} ---", flush=True)
    # Condition A: OFF
    res_a = run_attack_sample(sid, use_random_start=False)
    res_a["xadv_pil"].save(f"{out_off_dir}/{sid}.png")
    del res_a["xadv_pil"]
    meta["off"].append(res_a)
    print(f"  [OFF] {sid} GradNorm={res_a['step1_grad_norm']:.4f} s_arc={res_a['s_arc_eot']:.4f} PSNR={res_a['psnr']:.2f}dB", flush=True)

    # Condition B: ON
    res_b = run_attack_sample(sid, use_random_start=True)
    res_b["xadv_pil"].save(f"{out_on_dir}/{sid}.png")
    del res_b["xadv_pil"]
    meta["on"].append(res_b)
    print(f"  [ON ] {sid} GradNorm={res_b['step1_grad_norm']:.4f} s_arc={res_b['s_arc_eot']:.4f} PSNR={res_b['psnr']:.2f}dB", flush=True)

with open("/tmp/ablation_rs/meta.json", "w") as f:
    json.dump(meta, f, indent=1)

print("Step 1 Attack Generation completed! Metadata saved to /tmp/ablation_rs/meta.json", flush=True)
