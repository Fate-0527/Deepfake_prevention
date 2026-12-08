# -*- coding: utf-8 -*-
"""Epsilon sweep benchmark: evaluate eps in [4/255, 8/255, 12/255, 16/255] on Blackwell GPU."""
import os, sys, time, gc
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from diffusers import QwenImageEditPlusPipeline, AutoencoderKLQwenImage
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
from differentiable_arcface import DifferentiableArcFace

DEV = "cuda:0"
torch.cuda.set_device(0)

SRC = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.png"
if not os.path.exists(SRC):
    SRC = "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/data/sources_celebahq/img00000001.png"
TARGET = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.jpg"
if not os.path.exists(TARGET):
    TARGET = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.png"
KPS_FILE = "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/data/source_kps_vae.npy"
if not os.path.exists(KPS_FILE):
    KPS_FILE = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/source_kps_vae.npy"

OUT_DIR = "/tmp/epsilon_sweep_exp"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Standalone VAE & ArcFace for attack
print(">>> Loading VAE and ArcFace for Epsilon Sweep...", flush=True)
vae = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)

ARC_ONNX = "/home/deepfake/Proactive_Defense/InstantID-faceswap/models/antelopev2/glintr100.onnx"
arc = DifferentiableArcFace(ARC_ONNX, DEV)

head = Image.open(SRC).convert("RGB")
vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, head.size[0]/head.size[1])
x01 = torch.from_numpy(np.array(head.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)

kps = np.load(KPS_FILE) if os.path.exists(KPS_FILE) else np.zeros((5,2))
theta = arc._theta(kps, vw, vh)

def vae_lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
def arc_emb(x): return arc.embed(x*255.0, kps, theta)

with torch.no_grad():
    z_clean = vae_lat(x01).detach()
    e_clean = arc_emb(x01).detach()

def cosd(a,b): return 1.0 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).mean()

EPSILONS = [4, 8, 12, 16]
protected_images = {}
quality_results = {}

for ep_val in EPSILONS:
    eps_float = ep_val / 255.0
    print(f"\n>>> Optimizing Bounded C&W for EPS = {ep_val}/255 ({eps_float:.4f})...", flush=True)
    w = (torch.randn_like(x01) * 0.255).requires_grad_(True)
    opt = torch.optim.Adam([w], lr=0.01)
    
    for step in range(200):
        opt.zero_grad(set_to_none=True)
        delta = eps_float * torch.tanh(w)
        x_adv = (x01 + delta).clamp(0,1)
        dvae = cosd(vae_lat(x_adv), z_clean)
        did = cosd(arc_emb(x_adv), e_clean)
        lp = delta.flatten().norm(p=2)
        loss = lp + 200.0 * (torch.clamp(1.0 - dvae, min=-0.05) + torch.clamp(1.0 - did, min=-0.05))
        loss.backward()
        opt.step()
        
    final_x = (x01 + eps_float * torch.tanh(w)).clamp(0,1)
    arr_adv = (final_x[0].detach().permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)
    arr_clean = (x01[0].permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)
    
    p_val = psnr(arr_clean, arr_adv, data_range=255)
    s_val = ssim(arr_clean, arr_adv, channel_axis=2, data_range=255)
    linf_val = np.max(np.abs(arr_clean.astype(float) - arr_adv.astype(float)))
    mean_l1_val = np.mean(np.abs(arr_clean.astype(float) - arr_adv.astype(float)))
    
    save_path = f"{OUT_DIR}/protected_eps_{ep_val}.png"
    Image.fromarray(arr_adv).save(save_path)
    protected_images[ep_val] = save_path
    quality_results[ep_val] = {
        "psnr": p_val, "ssim": s_val, "linf": linf_val, "mean_l1": mean_l1_val,
        "dvae": dvae.item(), "did": did.item()
    }
    print(f"  [EPS {ep_val}/255] PSNR: {p_val:.2f} dB, SSIM: {s_val:.4f}, Mean L1: {mean_l1_val:.2f}/255, D_vae: {dvae.item():.4f}, D_id: {did.item():.4f}", flush=True)

# Save Clean image
clean_save_path = f"{OUT_DIR}/clean_head.png"
Image.fromarray(arr_clean).save(clean_save_path)

del vae
torch.cuda.empty_cache()
gc.collect()

# 2. Generate Qwen 2511 Swaps
print("\n>>> Loading Qwen 2511 Pipeline for Face Swap evaluation...", flush=True)
pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16).to(DEV)
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs", 1.0)
pipe.set_progress_bar_config(disable=True)

PROMPT = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, and nose structure of Picture 2. copy the eye direction, head rotation, and micro-expressions from Picture 1. high quality, sharp details, 4k"
body_img = Image.open(TARGET).convert("RGB")

print("  Generating Clean Swap...", flush=True)
swap_clean = pipe(image=[body_img, Image.open(clean_save_path)], prompt=PROMPT, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0]
swap_clean.save(f"{OUT_DIR}/swap_clean.png")

swap_results = {}
for ep_val in EPSILONS:
    print(f"  Generating Swap for EPS {ep_val}/255...", flush=True)
    swap_prot = pipe(image=[body_img, Image.open(protected_images[ep_val])], prompt=PROMPT, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0]
    swap_prot.save(f"{OUT_DIR}/swap_eps_{ep_val}.png")
    swap_results[ep_val] = f"{OUT_DIR}/swap_eps_{ep_val}.png"

del pipe
torch.cuda.empty_cache()
gc.collect()

# 3. Calculate ArcFace ISM & CIDR with arc
def get_emb_onnx(pil_img):
    arr = (torch.from_numpy(np.array(pil_img.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)*255.0)
    with torch.no_grad():
        emb = arc.embed(arr, kps, theta).cpu().numpy()[0]
    return emb

def cos_sim(e1, e2):
    return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

src_emb = get_emb_onnx(head)
c_emb = get_emb_onnx(Image.open(f"{OUT_DIR}/swap_clean.png"))
clean_ism = cos_sim(src_emb, c_emb)

final_rows = []
for ep_val in EPSILONS:
    p_emb = get_emb_onnx(Image.open(swap_results[ep_val]))
    prot_ism = cos_sim(src_emb, p_emb)
    cidr = (1.0 - prot_ism / (clean_ism + 1e-7)) * 100.0
    q = quality_results[ep_val]
    final_rows.append({
        "eps": f"{ep_val}/255",
        "psnr": q["psnr"],
        "ssim": q["ssim"],
        "mean_l1": q["mean_l1"],
        "clean_ism": clean_ism,
        "prot_ism": prot_ism,
        "cidr": cidr
    })

# Render 2x5 Comparison Grid
fig, axes = plt.subplots(2, 5, figsize=(25, 10), facecolor="#111118")

# Row 1: Heads (Clean + 4 Protected)
axes[0, 0].imshow(arr_clean)
axes[0, 0].set_title("Clean Reference Head\nPSNR: ∞ | SSIM: 1.0", color="#ffffff", fontsize=12, fontweight="bold")
axes[0, 0].axis("off")

for idx, ep_val in enumerate(EPSILONS):
    prot_arr = np.array(Image.open(protected_images[ep_val]).convert("RGB"))
    q = quality_results[ep_val]
    axes[0, idx+1].imshow(prot_arr)
    axes[0, idx+1].set_title(f"Bounded CW (ε = {ep_val}/255)\nPSNR: {q['psnr']:.2f} dB | SSIM: {q['ssim']:.4f}", color="#00ffcc", fontsize=12, fontweight="bold")
    axes[0, idx+1].axis("off")

# Row 2: Face Swaps
swap_clean_arr = np.array(Image.open(f"{OUT_DIR}/swap_clean.png").convert("RGB"))
axes[1, 0].imshow(swap_clean_arr)
axes[1, 0].set_title(f"Clean Face Swap\nArcFace ISM: {clean_ism:.4f}", color="#ff5555", fontsize=12, fontweight="bold")
axes[1, 0].axis("off")

for idx, ep_val in enumerate(EPSILONS):
    sw_arr = np.array(Image.open(swap_results[ep_val]).convert("RGB"))
    r = final_rows[idx]
    axes[1, idx+1].imshow(sw_arr)
    axes[1, idx+1].set_title(f"Protected Swap (ε = {ep_val}/255)\nISM: {r['prot_ism']:.4f} | CIDR: {r['cidr']:.1f}%", color="#00ffcc", fontsize=12, fontweight="bold")
    axes[1, idx+1].axis("off")

plt.tight_layout(pad=2.5)
GRID_OUT = f"{OUT_DIR}/epsilon_sweep_2x5_grid.png"
plt.savefig(GRID_OUT, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()

lines = []
lines.append("="*95)
lines.append("=== EPSILON SWEEP ABLATION STUDY RESULTS: BOUNDED C&W [4/255, 8/255, 12/255, 16/255] ===")
lines.append("="*95)
lines.append(f"{'Epsilon Budget':<16} | {'Max Linf':<10} | {'Mean L1':<10} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'Prot ISM':<10} | {'CIDR (%)':<10}")
lines.append("-" * 95)
lines.append(f"{'Clean (No Prot)':<16} | {'0.0/255':<10} | {'0.00':<10} | {'Infinity':<10} | {'1.0000':<8} | {clean_ism:<10.4f} | {'0.00%':<10}")

for r in final_rows:
    lines.append(f"{r['eps']:<16} | {r['eps']:<10} | {r['mean_l1']:<10.2f} | {r['psnr']:<10.2f} | {r['ssim']:<8.4f} | {r['prot_ism']:<10.4f} | {r['cidr']:<10.2f}%")
lines.append("="*95)

out_text = "\n".join(lines)
print(out_text, flush=True)

with open("/tmp/epsilon_sweep_results.txt", "w") as f:
    f.write(out_text)
