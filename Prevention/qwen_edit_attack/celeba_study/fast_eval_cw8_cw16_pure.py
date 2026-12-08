# -*- coding: utf-8 -*-
"""Streamlined fast comparison of Pure CW vs Bounded CW (eps=8/255) vs Bounded CW (eps=16/255)."""
import os, sys, time, gc
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from diffusers import QwenImageEditPlusPipeline, AutoencoderKLQwenImage
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
from differentiable_arcface import DifferentiableArcFace

DEV = "cuda:0"
torch.cuda.set_device(0)

SRC = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.png"
TARGET = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.jpg"
if not os.path.exists(TARGET):
    TARGET = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.png"

OUT_DIR = "/tmp/cw_eps8_comparison"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load standalone VAE & ArcFace for attack
print(">>> Loading VAE and ArcFace for optimization...", flush=True)
vae = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)

ARC_ONNX = "/home/deepfake/Proactive_Defense/InstantID-faceswap/models/antelopev2/glintr100.onnx"
arc = DifferentiableArcFace(ARC_ONNX, DEV)

head = Image.open(SRC).convert("RGB")
vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, head.size[0]/head.size[1])
x01 = torch.from_numpy(np.array(head.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)

kps = np.zeros((5,2))
theta = arc._theta(kps, vw, vh)

def vae_lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
def arc_emb(x): return arc.embed(x*255.0, kps, theta)

with torch.no_grad():
    z_clean = vae_lat(x01).detach()
    e_clean = arc_emb(x01).detach()

def cosd(a,b): return 1.0 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).mean()

# Attack 1: Pure CW
print(">>> [1/3] Pure CW optimization...", flush=True)
w_pure = torch.randn_like(x01, requires_grad=True)
opt_pure = torch.optim.Adam([w_pure], lr=0.01)
for step in range(200):
    opt_pure.zero_grad(set_to_none=True)
    x_adv = 0.5 * (torch.tanh(w_pure) + 1.0)
    delta = x_adv - x01
    dvae = cosd(vae_lat(x_adv), z_clean)
    did = cosd(arc_emb(x_adv), e_clean)
    loss = delta.flatten().norm(p=2) + 200.0 * (torch.clamp(1.0 - dvae, min=-0.05) + torch.clamp(1.0 - did, min=-0.05))
    loss.backward()
    opt_pure.step()
x_pure = 0.5 * (torch.tanh(w_pure) + 1.0)

# Attack 2: Bounded CW (EPS=8/255)
print(">>> [2/3] Bounded CW (EPS=8/255) optimization...", flush=True)
w_8 = (torch.randn_like(x01) * 0.255).requires_grad_(True)
opt_8 = torch.optim.Adam([w_8], lr=0.01)
for step in range(200):
    opt_8.zero_grad(set_to_none=True)
    delta = (8.0/255.0) * torch.tanh(w_8)
    x_adv = (x01 + delta).clamp(0,1)
    dvae = cosd(vae_lat(x_adv), z_clean)
    did = cosd(arc_emb(x_adv), e_clean)
    loss = delta.flatten().norm(p=2) + 200.0 * (torch.clamp(1.0 - dvae, min=-0.05) + torch.clamp(1.0 - did, min=-0.05))
    loss.backward()
    opt_8.step()
x_8 = (x01 + (8.0/255.0) * torch.tanh(w_8)).clamp(0,1)

# Attack 3: Bounded CW (EPS=16/255)
print(">>> [3/3] Bounded CW (EPS=16/255) optimization...", flush=True)
w_16 = (torch.randn_like(x01) * 0.255).requires_grad_(True)
opt_16 = torch.optim.Adam([w_16], lr=0.01)
for step in range(200):
    opt_16.zero_grad(set_to_none=True)
    delta = (16.0/255.0) * torch.tanh(w_16)
    x_adv = (x01 + delta).clamp(0,1)
    dvae = cosd(vae_lat(x_adv), z_clean)
    did = cosd(arc_emb(x_adv), e_clean)
    loss = delta.flatten().norm(p=2) + 200.0 * (torch.clamp(1.0 - dvae, min=-0.05) + torch.clamp(1.0 - did, min=-0.05))
    loss.backward()
    opt_16.step()
x_16 = (x01 + (16.0/255.0) * torch.tanh(w_16)).clamp(0,1)

# Convert to uint8
arr_clean = (x01[0].permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)
arr_pure = (x_pure[0].detach().permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)
arr_8 = (x_8[0].detach().permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)
arr_16 = (x_16[0].detach().permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)

Image.fromarray(arr_clean).save(f"{OUT_DIR}/clean.png")
Image.fromarray(arr_pure).save(f"{OUT_DIR}/pure.png")
Image.fromarray(arr_8).save(f"{OUT_DIR}/bounded_8.png")
Image.fromarray(arr_16).save(f"{OUT_DIR}/bounded_16.png")

del vae
torch.cuda.empty_cache()
gc.collect()

# Quality Metrics
def calc_metrics(clean_np, adv_np):
    p = psnr(clean_np, adv_np, data_range=255)
    s = ssim(clean_np, adv_np, channel_axis=2, data_range=255)
    linf = np.max(np.abs(clean_np.astype(float) - adv_np.astype(float)))
    mean_l1 = np.mean(np.abs(clean_np.astype(float) - adv_np.astype(float)))
    return p, s, linf, mean_l1

p_pure, s_pure, linf_pure, l1_pure = calc_metrics(arr_clean, arr_pure)
p_8, s_8, linf_8, l1_8 = calc_metrics(arr_clean, arr_8)
p_16, s_16, linf_16, l1_16 = calc_metrics(arr_clean, arr_16)

# 2. Generate Face Swaps with Qwen 2511
print(">>> Generating Qwen 2511 Swaps directly on GPU...", flush=True)
pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16).to(DEV)
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs", 1.0)
pipe.set_progress_bar_config(disable=True)

PROMPT = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, and nose structure of Picture 2. copy the eye direction, head rotation, and micro-expressions from Picture 1. high quality, sharp details, 4k"
body_img = Image.open(TARGET).convert("RGB")

swap_clean = pipe(image=[body_img, Image.open(f"{OUT_DIR}/clean.png")], prompt=PROMPT, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0]
swap_pure = pipe(image=[body_img, Image.open(f"{OUT_DIR}/pure.png")], prompt=PROMPT, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0]
swap_8 = pipe(image=[body_img, Image.open(f"{OUT_DIR}/bounded_8.png")], prompt=PROMPT, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0]
swap_16 = pipe(image=[body_img, Image.open(f"{OUT_DIR}/bounded_16.png")], prompt=PROMPT, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0]

def get_emb_onnx(pil_img):
    arr = (torch.from_numpy(np.array(pil_img.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)*255.0)
    with torch.no_grad():
        emb = arc.embed(arr, kps, theta).cpu().numpy()[0]
    return emb

def cos_sim(e1, e2):
    return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

src_emb = get_emb_onnx(head)
c_emb = get_emb_onnx(swap_clean)
pure_emb = get_emb_onnx(swap_pure)
e8_emb = get_emb_onnx(swap_8)
e16_emb = get_emb_onnx(swap_16)

ism_clean = cos_sim(src_emb, c_emb)
ism_pure = cos_sim(src_emb, pure_emb)
ism_8 = cos_sim(src_emb, e8_emb)
ism_16 = cos_sim(src_emb, e16_emb)

cidr_pure = (1.0 - ism_pure / ism_clean) * 100.0
cidr_8 = (1.0 - ism_8 / ism_clean) * 100.0
cidr_16 = (1.0 - ism_16 / ism_clean) * 100.0

res = f"""
========================================================================================================
=== FINAL EMPIRICAL RESULTS: PURE CW vs BOUNDED CW (EPS=8/255) vs BOUNDED CW (EPS=16/255) ===
========================================================================================================
{'Method / Setting':<30} | {'Max Linf':<10} | {'Mean L1':<10} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'Swap ISM':<10} | {'CIDR (%)':<10}
--------------------------------------------------------------------------------------------------------
{'Clean (No Protection)':<30} | {'0.0/255':<10} | {'0.00':<10} | {'Infinity':<10} | {'1.0000':<8} | {ism_clean:<10.4f} | {'0.00%':<10}
{'Pure C&W (No Bound)':<30} | {f'{linf_pure:.1f}/255':<10} | {l1_pure:<10.2f} | {p_pure:<10.2f} | {s_pure:<8.4f} | {ism_pure:<10.4f} | {cidr_pure:<10.2f}%
{'Bounded C&W (EPS=8/255)':<30} | {f'{linf_8:.1f}/255':<10} | {l1_8:<10.2f} | {p_8:<10.2f} | {s_8:<8.4f} | {ism_8:<10.4f} | {cidr_8:<10.2f}%
{'Bounded C&W (EPS=16/255)':<30} | {f'{linf_16:.1f}/255':<10} | {l1_16:<10.2f} | {p_16:<10.2f} | {s_16:<8.4f} | {ism_16:<10.4f} | {cidr_16:<10.2f}%
========================================================================================================
"""
print(res, flush=True)

with open("/tmp/pure_vs_eps8_vs_eps16_results.txt", "w") as f:
    f.write(res)
