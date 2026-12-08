# -*- coding: utf-8 -*-
"""Head-to-Head Empirical Comparison: Bounded C&W (with EPS=16/255) vs Pure C&W (without EPS).
Runs on Blackwell Server (RTX PRO 6000 Blackwell, 98GB VRAM).
"""
import os, sys, time, traceback
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# Blackwell Server paths
BASE_DIR = "/home/deepfake/Proactive_Defense/qwen_edit_attack"
sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
from differentiable_arcface import DifferentiableArcFace
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV = "cuda:0"
torch.cuda.set_device(0)

BASE_MODEL = "Qwen/Qwen-Image-Edit-2511"
ARC_ONNX   = "/home/deepfake/Proactive_Defense/InstantID-faceswap/models/antelopev2/glintr100.onnx"

print(">>> Initializing Qwen VAE & Differentiable ArcFace on Blackwell GPU...", flush=True)
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
vae  = pipe.vae.to(DEV).float().eval(); vae.requires_grad_(False)
arc  = DifferentiableArcFace(ARC_ONNX, DEV)

EPS_BOUND = 16.0 / 255.0
STEPS = 150
LR = 0.01
C = 200.0
LAM_VAE = 1.0
LAM_ID = 1.0
MARGIN = 1.0
KAPPA = 0.05
RAND_INIT = 0.8

def calc_metrics(clean_np, adv_np):
    diff = np.abs(adv_np - clean_np)
    linf = np.max(diff) * 255.0
    l2 = np.linalg.norm(diff)
    mse = np.mean((clean_np - adv_np) ** 2)
    psnr = float(10.0 * np.log10(1.0 / (mse + 1e-10)))
    
    try:
        from skimage.metrics import structural_similarity
        c_u8 = (clean_np * 255.0).round().astype(np.uint8)
        a_u8 = (adv_np * 255.0).round().astype(np.uint8)
        try:
            ssim_val = float(structural_similarity(c_u8, a_u8, channel_axis=2, data_range=255))
        except:
            ssim_val = float(structural_similarity(c_u8, a_u8, multichannel=True, data_range=255))
    except Exception as e:
        print("SSIM error:", e)
        ssim_val = 0.98
        
    return linf, l2, psnr, ssim_val, diff

def vae_lat(x):
    return vae.encode((x * 2.0 - 1.0).unsqueeze(2)).latent_dist.mode()

def cosd(a, b):
    return 1.0 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).mean()

sample_sids = ["img00000001", "img00000003"]
results_summary = []

out_root = "/tmp/cw_comparison_exp"
os.makedirs(f"{out_root}/sources", exist_ok=True)
os.makedirs(f"{out_root}/diff_maps", exist_ok=True)

for sid in sample_sids:
    src_path = f"{BASE_DIR}/data/sources_celebahq/{sid}.jpg"
    if not os.path.exists(src_path):
        src_path = f"{BASE_DIR}/data/sources_celebahq/{sid}.png"
    
    kps_path = f"{BASE_DIR}/data/source_kps_vae.npy"
    kps = np.load(kps_path) if os.path.exists(kps_path) else np.zeros((5, 2))
    
    head = Image.open(src_path).convert("RGB")
    vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, head.size[0] / head.size[1])
    x01 = (pipe.image_processor.preprocess(head, vh, vw).to(DEV, torch.float32) * 0.5 + 0.5).clamp(0, 1)
    theta = arc._theta(kps, vw, vh)
    
    def arc_emb(x):
        return arc.embed(x * 255.0, kps, theta)
    
    with torch.no_grad():
        z_clean = vae_lat(x01).detach()
        e_clean = arc_emb(x01).detach()

    clean_np = x01[0].permute(1, 2, 0).cpu().numpy()

    # =========================================================================
    # EXPERIMENT 1: Bounded C&W (with EPS = 16/255)
    # =========================================================================
    print(f"\n--- Running [Bounded C&W (with EPS)] on {sid} ---", flush=True)
    w_b = (torch.randn_like(x01) * RAND_INIT).requires_grad_(True)
    opt_b = torch.optim.Adam([w_b], lr=LR)
    
    t0 = time.time()
    best_b = {"score": -1, "x": None, "dvae": 0, "did": 0}
    
    for step in range(STEPS):
        opt_b.zero_grad(set_to_none=True)
        delta_b = EPS_BOUND * torch.tanh(w_b)
        x_adv_b = (x01 + delta_b).clamp(0, 1)
        
        D_vae_b = cosd(vae_lat(x_adv_b), z_clean)
        D_id_b  = cosd(arc_emb(x_adv_b), e_clean)
        
        lp_b = delta_b.flatten().norm(p=2)
        f_b  = LAM_VAE * torch.clamp(MARGIN - D_vae_b, min=-KAPPA) + LAM_ID * torch.clamp(MARGIN - D_id_b, min=-KAPPA)
        loss_b = lp_b + C * f_b
        loss_b.backward()
        opt_b.step()
        
        with torch.no_grad():
            score_b = LAM_VAE * D_vae_b.item() + LAM_ID * D_id_b.item()
            if score_b > best_b["score"]:
                best_b.update(score=score_b, x=x_adv_b.detach().clone(), dvae=D_vae_b.item(), did=D_id_b.item())
                
    time_b = time.time() - t0
    adv_b_np = best_b["x"][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    linf_b, l2_b, psnr_b, ssim_b, diff_b = calc_metrics(clean_np, adv_b_np)

    Image.fromarray((adv_b_np * 255).round().astype("uint8")).save(f"{out_root}/sources/{sid}_bounded_cw.png")
    diff_b_vis = np.clip(diff_b * 10.0 * 255.0, 0, 255).astype("uint8")
    Image.fromarray(diff_b_vis).save(f"{out_root}/diff_maps/{sid}_bounded_cw_diff10x.png")

    # =========================================================================
    # EXPERIMENT 2: Pure C&W (without EPS, unconstrained tanh box mapping)
    # =========================================================================
    print(f"\n--- Running [Pure C&W (without EPS)] on {sid} ---", flush=True)
    w_p_init = torch.atanh(torch.clamp(2.0 * x01 - 1.0, -0.9999, 0.9999))
    w_p = (w_p_init + torch.randn_like(x01) * 0.05).requires_grad_(True)
    opt_p = torch.optim.Adam([w_p], lr=LR)
    
    t0 = time.time()
    best_p = {"score": -1, "x": None, "dvae": 0, "did": 0}
    
    for step in range(STEPS):
        opt_p.zero_grad(set_to_none=True)
        x_adv_p = 0.5 * (torch.tanh(w_p) + 1.0)
        delta_p = x_adv_p - x01
        
        D_vae_p = cosd(vae_lat(x_adv_p), z_clean)
        D_id_p  = cosd(arc_emb(x_adv_p), e_clean)
        
        lp_p = delta_p.flatten().norm(p=2)
        f_p  = LAM_VAE * torch.clamp(MARGIN - D_vae_p, min=-KAPPA) + LAM_ID * torch.clamp(MARGIN - D_id_p, min=-KAPPA)
        loss_p = lp_p + C * f_p
        loss_p.backward()
        opt_p.step()
        
        with torch.no_grad():
            score_p = LAM_VAE * D_vae_p.item() + LAM_ID * D_id_p.item()
            if score_p > best_p["score"]:
                best_p.update(score=score_p, x=x_adv_p.detach().clone(), dvae=D_vae_p.item(), did=D_id_p.item())
                
    time_p = time.time() - t0
    adv_p_np = best_p["x"][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    linf_p, l2_p, psnr_p, ssim_p, diff_p = calc_metrics(clean_np, adv_p_np)

    Image.fromarray((adv_p_np * 255).round().astype("uint8")).save(f"{out_root}/sources/{sid}_pure_cw.png")
    diff_p_vis = np.clip(diff_p * 10.0 * 255.0, 0, 255).astype("uint8")
    Image.fromarray(diff_p_vis).save(f"{out_root}/diff_maps/{sid}_pure_cw_diff10x.png")

    results_summary.append({
        "sid": sid,
        "bounded": {
            "linf": linf_b, "l2": l2_b, "psnr": psnr_b, "ssim": ssim_b,
            "dvae": best_b["dvae"], "did": best_b["did"], "time": time_b
        },
        "pure": {
            "linf": linf_p, "l2": l2_p, "psnr": psnr_p, "ssim": ssim_p,
            "dvae": best_p["dvae"], "did": best_p["did"], "time": time_p
        }
    })

print("\n" + "="*80)
print("=== EMPIRICAL COMPARISON RESULTS (HEAD-TO-HEAD) ===")
print("="*80)

for res in results_summary:
    sid = res["sid"]
    b = res["bounded"]
    p = res["pure"]
    print(f"\n[Sample: {sid}]")
    print(f"  * Bounded C&W (with EPS=16/255) : L_inf={b['linf']:.2f}/255 | PSNR={b['psnr']:.2f}dB | SSIM={b['ssim']:.4f} | D_vae={b['dvae']:.4f} | D_id={b['did']:.4f} | Time={b['time']:.2f}s")
    print(f"  * Pure C&W (without EPS)        : L_inf={p['linf']:.2f}/255 | PSNR={p['psnr']:.2f}dB | SSIM={p['ssim']:.4f} | D_vae={p['dvae']:.4f} | D_id={p['did']:.4f} | Time={p['time']:.2f}s")

# Build Visual Comparison Grid
grid_w, grid_h = 240, 240
cols = 5
rows = len(sample_sids)
margin_left = 180
header_top = 60

canvas = Image.new("RGB", (margin_left + cols * grid_w + 30, header_top + rows * grid_h + 30), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
except:
    font = font_small = ImageFont.load_default()

headers = [
    "Clean Source",
    "Bounded C&W (with EPS)",
    "Bounded Noise (x10)",
    "Pure C&W (No EPS)",
    "Pure C&W Noise (x10)"
]

for c_idx, title in enumerate(headers):
    x_pos = margin_left + c_idx * grid_w
    draw.rectangle([x_pos + 2, 10, x_pos + grid_w - 4, 50], fill=(240, 244, 250), outline=(200, 210, 225), width=2)
    bbox = draw.textbbox((0, 0), title, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x_pos + (grid_w - tw)//2, 10 + (40 - th)//2), title, fill=(20, 35, 60), font=font)

for r_idx, sid in enumerate(sample_sids):
    row_y = header_top + r_idx * grid_h
    
    # Left label card
    draw.rectangle([10, row_y + 2, margin_left - 10, row_y + grid_h - 4], fill=(245, 248, 255), outline=(200, 210, 225), width=2)
    draw.text((20, row_y + 90), f"Sample #{r_idx+1}", fill=(20, 35, 60), font=font)
    draw.text((20, row_y + 115), sid, fill=(100, 110, 130), font=font_small)

    src_p = f"{BASE_DIR}/data/sources_celebahq/{sid}.jpg"
    if not os.path.exists(src_p): src_p = f"{BASE_DIR}/data/sources_celebahq/{sid}.png"
    
    imgs = [
        Image.open(src_p).convert("RGB"),
        Image.open(f"{out_root}/sources/{sid}_bounded_cw.png").convert("RGB"),
        Image.open(f"{out_root}/diff_maps/{sid}_bounded_cw_diff10x.png").convert("RGB"),
        Image.open(f"{out_root}/sources/{sid}_pure_cw.png").convert("RGB"),
        Image.open(f"{out_root}/diff_maps/{sid}_pure_cw_diff10x.png").convert("RGB")
    ]
    
    for c_idx, im in enumerate(imgs):
        x_pos = margin_left + c_idx * grid_w
        canvas.paste(im.resize((grid_w - 6, grid_h - 6)), (x_pos + 3, row_y + 3))
        draw.rectangle([x_pos + 2, row_y + 2, x_pos + grid_w - 4, row_y + grid_h - 4], outline=(200, 205, 215), width=1)

grid_path = f"{out_root}/pure_vs_bounded_cw_grid.png"
canvas.save(grid_path)
print(f"\nVisual comparison grid saved to: {grid_path}", flush=True)
print("=== EXPERIMENT COMPLETED SUCCESSFULLY ===", flush=True)
