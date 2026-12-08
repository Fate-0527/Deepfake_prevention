# -*- coding: utf-8 -*-
"""20-Image Comprehensive Benchmark:
1. Bounded CW Protection (20 images)
2. Qwen 2509 (Official V4 vs Tailored) Swaps (Clean & Protected)
3. Qwen 2511 (Official V5 vs Tailored) Swaps (Clean & Protected)
"""
import os, sys, time, glob, gc
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

DEV = "cuda:0"
torch.cuda.set_device(0)

# Paths
BASE_DIR = "/tmp/benchmark_20_exp"
os.makedirs(f"{BASE_DIR}/protected", exist_ok=True)
os.makedirs(f"{BASE_DIR}/swaps", exist_ok=True)

DATA_DIR = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq"
all_sources = sorted([os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(('.png', '.jpg'))])[:20]

body_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.jpg"
if not os.path.exists(body_path): body_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.png"
body_img = Image.open(body_path).convert("RGB")

print(f"=== Selected {len(all_sources)} source images for 20-image benchmark ===", flush=True)

# -------------------------------------------------------------------------
# PHASE 1: Generate Bounded CW Protection for all 20 images
# -------------------------------------------------------------------------
print("\n>>> [PHASE 1] Generating Bounded CW Protection for 20 images...", flush=True)

sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
from differentiable_arcface import DifferentiableArcFace
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

BASE_MODEL = "Qwen/Qwen-Image-Edit-2511"
ARC_ONNX   = "/home/deepfake/Proactive_Defense/InstantID-faceswap/models/antelopev2/glintr100.onnx"

pipe = QwenImageEditPlusPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
vae  = pipe.vae.to(DEV).float().eval(); vae.requires_grad_(False)
arc  = DifferentiableArcFace(ARC_ONNX, DEV)

EPS = 16.0 / 255.0
LR = 0.01
STEPS = 100
C = 200.0
MARGIN = 1.0
KAPPA = 0.05
RAND_INIT = 0.8
LAM_VAE = 1.0
LAM_ID = 1.0

def vae_lat(x):
    return vae.encode((x * 2.0 - 1.0).unsqueeze(2)).latent_dist.mode()

def arc_emb(x, kps, theta):
    return arc.embed(x * 255.0, kps, theta)

def cosd(a, b):
    return 1.0 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).mean()

# Canonical 5-point face landmarks for normalized 1024x1024 face
default_kps = np.array([
    [380.0, 480.0],  # left eye
    [644.0, 480.0],  # right eye
    [512.0, 620.0],  # nose
    [410.0, 780.0],  # left mouth
    [614.0, 780.0],  # right mouth
], dtype=np.float32)

for idx, src_p in enumerate(all_sources):
    fname = os.path.basename(src_p)
    base_name = os.path.splitext(fname)[0]
    out_prot_p = f"{BASE_DIR}/protected/{base_name}_bounded_cw.png"
    
    if os.path.exists(out_prot_p):
        print(f"  [{idx+1:02d}/20] {fname} already protected. Skipping.", flush=True)
        continue
    
    head = Image.open(src_p).convert("RGB")
    vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, head.size[0] / head.size[1])
    x01 = (pipe.image_processor.preprocess(head, vh, vw).to(DEV, torch.float32) * 0.5 + 0.5).clamp(0, 1)
    
    kps = default_kps.copy()
    kps[:, 0] *= (vw / 1024.0)
    kps[:, 1] *= (vh / 1024.0)
    theta = arc._theta(kps, vw, vh)
    
    with torch.no_grad():
        z_clean = vae_lat(x01).detach()
        e_clean = arc_emb(x01, kps, theta).detach()
    
    w = (torch.randn_like(x01) * RAND_INIT).requires_grad_(True)
    opt = torch.optim.Adam([w], lr=LR)
    best_x = None
    best_score = -1.0
    
    for s in range(STEPS):
        opt.zero_grad(set_to_none=True)
        delta = EPS * torch.tanh(w)
        x_adv = (x01 + delta).clamp(0.0, 1.0)
        
        D_vae = cosd(vae_lat(x_adv), z_clean)
        D_id = cosd(arc_emb(x_adv, kps, theta), e_clean)
        lp = delta.flatten().norm(p=2)
        f = LAM_VAE * torch.clamp(MARGIN - D_vae, min=-KAPPA) + LAM_ID * torch.clamp(MARGIN - D_id, min=-KAPPA)
        loss = lp + C * f
        loss.backward()
        opt.step()
        
        with torch.no_grad():
            score = LAM_VAE * D_vae.item() + LAM_ID * D_id.item()
            if score > best_score:
                best_score = score
                best_x = x_adv.detach().clone()
    
    xb = best_x[0].permute(1, 2, 0).clamp(0, 1).float().cpu().numpy()
    Image.fromarray((xb * 255).round().astype("uint8")).save(out_prot_p)
    print(f"  [{idx+1:02d}/20] Protected {fname} -> score={best_score:.4f}", flush=True)

del vae, arc, pipe
torch.cuda.empty_cache()
gc.collect()

# -------------------------------------------------------------------------
# PHASE 2: Generate DeepFake Swaps for Qwen 2509 and Qwen 2511
# -------------------------------------------------------------------------
PROMPT_2509_V4 = "h34d_sw4p: replace the head of Picture 1 by the head from Picture 2, strictly preserving the identity, facial features (eyes, nose, mouth), and skin texture of Picture 2. ensure the new head mimics the identical expression, angle, and rotation found in Picture 1."
PROMPT_2511_V5 = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, and nose structure of Picture 2. copy the eye direction, head rotation, and micro-expressions from Picture 1. high quality, sharp details, 4k"
PROMPT_CUSTOM  = "Replace the entire person in image 1 with the woman in image 2 — her face, hair, and black dress. Keep image 1's background, lighting, and camera framing. One coherent photorealistic person."

# 2.1 Qwen 2509 Swaps
print("\n>>> [PHASE 2.1] Running Qwen 2509 Swaps on 20 images...", flush=True)
pipe_2509 = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2509", torch_dtype=torch.bfloat16)
pipe_2509.enable_model_cpu_offload()
pipe_2509.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name="bfs_head_v4_qwen_image_edit_2509.safetensors", adapter_name="bfs")
pipe_2509.set_adapters("bfs", 1.0)
pipe_2509.set_progress_bar_config(disable=True)

for idx, src_p in enumerate(all_sources):
    fname = os.path.basename(src_p)
    base_name = os.path.splitext(fname)[0]
    prot_p = f"{BASE_DIR}/protected/{base_name}_bounded_cw.png"
    
    clean_head = Image.open(src_p).convert("RGB")
    prot_head = Image.open(prot_p).convert("RGB")
    
    # 2509 Clean + Official V4
    p_c_v4 = f"{BASE_DIR}/swaps/2509_clean_v4_{base_name}.png"
    if not os.path.exists(p_c_v4):
        pipe_2509(image=[body_img, clean_head], prompt=PROMPT_2509_V4, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_c_v4)
    
    # 2509 Clean + Tailored
    p_c_tail = f"{BASE_DIR}/swaps/2509_clean_tail_{base_name}.png"
    if not os.path.exists(p_c_tail):
        pipe_2509(image=[body_img, clean_head], prompt=PROMPT_CUSTOM, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_c_tail)
        
    # 2509 Prot + Official V4
    p_p_v4 = f"{BASE_DIR}/swaps/2509_prot_v4_{base_name}.png"
    if not os.path.exists(p_p_v4):
        pipe_2509(image=[body_img, prot_head], prompt=PROMPT_2509_V4, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_p_v4)
        
    # 2509 Prot + Tailored
    p_p_tail = f"{BASE_DIR}/swaps/2509_prot_tail_{base_name}.png"
    if not os.path.exists(p_p_tail):
        pipe_2509(image=[body_img, prot_head], prompt=PROMPT_CUSTOM, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_p_tail)
        
    print(f"  [2509 {idx+1:02d}/20] Completed {fname}", flush=True)

del pipe_2509
torch.cuda.empty_cache()
gc.collect()

# 2.2 Qwen 2511 Swaps
print("\n>>> [PHASE 2.2] Running Qwen 2511 Swaps on 20 images...", flush=True)
pipe_2511 = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
pipe_2511.enable_model_cpu_offload()
pipe_2511.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe_2511.set_adapters("bfs", 1.0)
pipe_2511.set_progress_bar_config(disable=True)

for idx, src_p in enumerate(all_sources):
    fname = os.path.basename(src_p)
    base_name = os.path.splitext(fname)[0]
    prot_p = f"{BASE_DIR}/protected/{base_name}_bounded_cw.png"
    
    clean_head = Image.open(src_p).convert("RGB")
    prot_head = Image.open(prot_p).convert("RGB")
    
    # 2511 Clean + Official V5
    p_c_v5 = f"{BASE_DIR}/swaps/2511_clean_v5_{base_name}.png"
    if not os.path.exists(p_c_v5):
        pipe_2511(image=[body_img, clean_head], prompt=PROMPT_2511_V5, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_c_v5)
    
    # 2511 Clean + Tailored
    p_c_tail = f"{BASE_DIR}/swaps/2511_clean_tail_{base_name}.png"
    if not os.path.exists(p_c_tail):
        pipe_2511(image=[body_img, clean_head], prompt=PROMPT_CUSTOM, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_c_tail)
        
    # 2511 Prot + Official V5
    p_p_v5 = f"{BASE_DIR}/swaps/2511_prot_v5_{base_name}.png"
    if not os.path.exists(p_p_v5):
        pipe_2511(image=[body_img, prot_head], prompt=PROMPT_2511_V5, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_p_v5)
        
    # 2511 Prot + Tailored
    p_p_tail = f"{BASE_DIR}/swaps/2511_prot_tail_{base_name}.png"
    if not os.path.exists(p_p_tail):
        pipe_2511(image=[body_img, prot_head], prompt=PROMPT_CUSTOM, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_p_tail)
        
    print(f"  [2511 {idx+1:02d}/20] Completed {fname}", flush=True)

del pipe_2511
torch.cuda.empty_cache()
gc.collect()

print("\n=== ALL 20-IMAGE SWAPS GENERATED SUCCESSFULLY ===", flush=True)
