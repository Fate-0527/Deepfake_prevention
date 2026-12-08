# -*- coding: utf-8 -*-
"""Generate Qwen 2509 Head V3 swaps for all 20 CelebA images and compute official V3 vs V4 vs V5 comparison."""
import os, sys, time, gc
import numpy as np
from PIL import Image
import torch
from diffusers import QwenImageEditPlusPipeline

DEV = "cuda:0"
torch.cuda.set_device(0)

BASE_DIR = "/tmp/benchmark_20_exp"
os.makedirs(f"{BASE_DIR}/swaps", exist_ok=True)

DATA_DIR = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq"
all_sources = sorted([os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(('.png', '.jpg'))])[:20]

body_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.jpg"
if not os.path.exists(body_path): body_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.png"
body_img = Image.open(body_path).convert("RGB")

PROMPT_2509_V3 = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2. ensure the head and body have correct anatomical proportions, and blend the skin tones, shadows, and lighting naturally so the final result appears as one coherent, realistic person."

print(">>> Loading Qwen 2509 Pipeline with BFS Head V3 directly to GPU...", flush=True)
pipe_2509 = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2509", torch_dtype=torch.bfloat16).to(DEV)
pipe_2509.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name="bfs_head_v3_qwen_image_edit_2509.safetensors", adapter_name="bfs")
pipe_2509.set_adapters("bfs", 1.0)
pipe_2509.set_progress_bar_config(disable=True)

for idx, src_p in enumerate(all_sources):
    fname = os.path.basename(src_p)
    base_name = os.path.splitext(fname)[0]
    prot_p = f"{BASE_DIR}/protected/{base_name}_bounded_cw.png"
    
    clean_head = Image.open(src_p).convert("RGB")
    prot_head = Image.open(prot_p).convert("RGB")
    
    # 2509 Clean + Official V3
    p_c_v3 = f"{BASE_DIR}/swaps/2509_clean_v3_{base_name}.png"
    if not os.path.exists(p_c_v3):
        pipe_2509(image=[body_img, clean_head], prompt=PROMPT_2509_V3, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_c_v3)
    
    # 2509 Prot + Official V3
    p_p_v3 = f"{BASE_DIR}/swaps/2509_prot_v3_{base_name}.png"
    if not os.path.exists(p_p_v3):
        pipe_2509(image=[body_img, prot_head], prompt=PROMPT_2509_V3, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(p_p_v3)
        
    print(f"  [2509 V3 {idx+1:02d}/20] Completed {fname}", flush=True)

del pipe_2509
torch.cuda.empty_cache()
gc.collect()

print(">>> Computing Final Statistics for V3 vs V4 vs V5 across 20 images...", flush=True)
sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
import insightface
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="antelopev2", root="/home/deepfake/Proactive_Defense/InstantID-faceswap", providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

def get_emb(img_p):
    if not os.path.exists(img_p): return None
    img = np.array(Image.open(img_p).convert("RGB"))[:, :, ::-1]
    faces = app.get(img)
    if len(faces) > 0: return faces[0].embedding
    return None

def cos_sim(e1, e2):
    if e1 is None or e2 is None: return None
    return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

metrics = {
    "2509_v3_clean": [], "2509_v3_prot": [], "2509_v3_cidr": [],
    "2509_v4_clean": [], "2509_v4_prot": [], "2509_v4_cidr": [],
    "2511_v5_clean": [], "2511_v5_prot": [], "2511_v5_cidr": [],
}

for src_p in all_sources:
    fname = os.path.basename(src_p)
    base_name = os.path.splitext(fname)[0]
    src_emb = get_emb(src_p)
    if src_emb is None: continue
    
    # 2509 V3
    c_emb = get_emb(f"{BASE_DIR}/swaps/2509_clean_v3_{base_name}.png")
    p_emb = get_emb(f"{BASE_DIR}/swaps/2509_prot_v3_{base_name}.png")
    c_ism = cos_sim(src_emb, c_emb)
    p_ism = cos_sim(src_emb, p_emb)
    if c_ism is not None and p_ism is not None:
        metrics["2509_v3_clean"].append(c_ism)
        metrics["2509_v3_prot"].append(p_ism)
        metrics["2509_v3_cidr"].append((1.0 - p_ism / (c_ism + 1e-7)) * 100.0)

    # 2509 V4
    c_emb = get_emb(f"{BASE_DIR}/swaps/2509_clean_v4_{base_name}.png")
    p_emb = get_emb(f"{BASE_DIR}/swaps/2509_prot_v4_{base_name}.png")
    c_ism = cos_sim(src_emb, c_emb)
    p_ism = cos_sim(src_emb, p_emb)
    if c_ism is not None and p_ism is not None:
        metrics["2509_v4_clean"].append(c_ism)
        metrics["2509_v4_prot"].append(p_ism)
        metrics["2509_v4_cidr"].append((1.0 - p_ism / (c_ism + 1e-7)) * 100.0)

    # 2511 V5
    c_emb = get_emb(f"{BASE_DIR}/swaps/2511_clean_v5_{base_name}.png")
    p_emb = get_emb(f"{BASE_DIR}/swaps/2511_prot_v5_{base_name}.png")
    c_ism = cos_sim(src_emb, c_emb)
    p_ism = cos_sim(src_emb, p_emb)
    if c_ism is not None and p_ism is not None:
        metrics["2511_v5_clean"].append(c_ism)
        metrics["2511_v5_prot"].append(p_ism)
        metrics["2511_v5_cidr"].append((1.0 - p_ism / (c_ism + 1e-7)) * 100.0)

lines = []
lines.append("="*90)
lines.append(f"=== OFFICIAL PROMPT BENCHMARK: QWEN 2509 (V3 vs V4) & QWEN 2511 (V5) [N=20] ===")
lines.append("="*90)
lines.append(f"{'Official Model & LoRA Version':<45} | {'Clean ISM':<12} | {'Prot ISM':<12} | {'CIDR (%)':<10}")
lines.append("-" * 90)

table = [
    ("Qwen 2509 - Official Head V3 (head_swap:)", np.mean(metrics["2509_v3_clean"]), np.mean(metrics["2509_v3_prot"]), np.mean(metrics["2509_v3_cidr"])),
    ("Qwen 2509 - Official Head V4 (h34d_sw4p:)", np.mean(metrics["2509_v4_clean"]), np.mean(metrics["2509_v4_prot"]), np.mean(metrics["2509_v4_cidr"])),
    ("Qwen 2511 - Official Head V5 (head_swap:)", np.mean(metrics["2511_v5_clean"]), np.mean(metrics["2511_v5_prot"]), np.mean(metrics["2511_v5_cidr"])),
]

for name, c_m, p_m, cdr in table:
    lines.append(f"{name:<45} | {c_m:<12.4f} | {p_m:<12.4f} | {cdr:<10.2f}%")
lines.append("="*90)

output_str = "\n".join(lines)
print(output_str, flush=True)

with open("/tmp/official_v3_v4_v5_results.txt", "w") as f:
    f.write(output_str)
