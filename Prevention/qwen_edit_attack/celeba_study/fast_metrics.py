# -*- coding: utf-8 -*-
"""Fast GPU result extractor for 20-image benchmark."""
import os, sys, glob, numpy as np
from PIL import Image

sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
import insightface
from insightface.app import FaceAnalysis

BASE_DIR = "/tmp/benchmark_20_exp"
DATA_DIR = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq"
all_sources = sorted([os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(('.png', '.jpg'))])[:20]

app = FaceAnalysis(name="antelopev2", root="/home/deepfake/Proactive_Defense/InstantID-faceswap", providers=['CUDAExecutionProvider'])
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
    "2509_v4_clean": [], "2509_v4_prot": [], "2509_v4_cidr": [],
    "2509_tail_clean": [], "2509_tail_prot": [], "2509_tail_cidr": [],
    "2511_v5_clean": [], "2511_v5_prot": [], "2511_v5_cidr": [],
    "2511_tail_clean": [], "2511_tail_prot": [], "2511_tail_cidr": [],
}

for src_p in all_sources:
    fname = os.path.basename(src_p)
    base_name = os.path.splitext(fname)[0]
    src_emb = get_emb(src_p)
    if src_emb is None: continue
    
    # 2509 V4
    c_emb = get_emb(f"{BASE_DIR}/swaps/2509_clean_v4_{base_name}.png")
    p_emb = get_emb(f"{BASE_DIR}/swaps/2509_prot_v4_{base_name}.png")
    c_ism = cos_sim(src_emb, c_emb)
    p_ism = cos_sim(src_emb, p_emb)
    if c_ism is not None and p_ism is not None:
        metrics["2509_v4_clean"].append(c_ism)
        metrics["2509_v4_prot"].append(p_ism)
        metrics["2509_v4_cidr"].append((1.0 - p_ism / (c_ism + 1e-7)) * 100.0)
        
    # 2509 Tailored
    c_emb = get_emb(f"{BASE_DIR}/swaps/2509_clean_tail_{base_name}.png")
    p_emb = get_emb(f"{BASE_DIR}/swaps/2509_prot_tail_{base_name}.png")
    c_ism = cos_sim(src_emb, c_emb)
    p_ism = cos_sim(src_emb, p_emb)
    if c_ism is not None and p_ism is not None:
        metrics["2509_tail_clean"].append(c_ism)
        metrics["2509_tail_prot"].append(p_ism)
        metrics["2509_tail_cidr"].append((1.0 - p_ism / (c_ism + 1e-7)) * 100.0)

    # 2511 V5
    c_emb = get_emb(f"{BASE_DIR}/swaps/2511_clean_v5_{base_name}.png")
    p_emb = get_emb(f"{BASE_DIR}/swaps/2511_prot_v5_{base_name}.png")
    c_ism = cos_sim(src_emb, c_emb)
    p_ism = cos_sim(src_emb, p_emb)
    if c_ism is not None and p_ism is not None:
        metrics["2511_v5_clean"].append(c_ism)
        metrics["2511_v5_prot"].append(p_ism)
        metrics["2511_v5_cidr"].append((1.0 - p_ism / (c_ism + 1e-7)) * 100.0)

    # 2511 Tailored
    c_emb = get_emb(f"{BASE_DIR}/swaps/2511_clean_tail_{base_name}.png")
    p_emb = get_emb(f"{BASE_DIR}/swaps/2511_prot_tail_{base_name}.png")
    c_ism = cos_sim(src_emb, c_emb)
    p_ism = cos_sim(src_emb, p_emb)
    if c_ism is not None and p_ism is not None:
        metrics["2511_tail_clean"].append(c_ism)
        metrics["2511_tail_prot"].append(p_ism)
        metrics["2511_tail_cidr"].append((1.0 - p_ism / (c_ism + 1e-7)) * 100.0)

lines = []
lines.append("="*85)
lines.append(f"=== 20-IMAGE BENCHMARK STATISTICAL RESULTS (N={len(metrics['2509_v4_clean'])}) ===")
lines.append("="*85)
lines.append(f"{'Condition':<40} | {'Clean ISM':<12} | {'Prot ISM':<12} | {'CIDR (%)':<10}")
lines.append("-" * 85)

summary_table = [
    ("Qwen 2509 - Official V4 (h34d_sw4p)", np.mean(metrics["2509_v4_clean"]), np.mean(metrics["2509_v4_prot"]), np.mean(metrics["2509_v4_cidr"])),
    ("Qwen 2509 - Scene-Tailored Prompt", np.mean(metrics["2509_tail_clean"]), np.mean(metrics["2509_tail_prot"]), np.mean(metrics["2509_tail_cidr"])),
    ("Qwen 2511 - Official V5 (head_swap)", np.mean(metrics["2511_v5_clean"]), np.mean(metrics["2511_v5_prot"]), np.mean(metrics["2511_v5_cidr"])),
    ("Qwen 2511 - Scene-Tailored Prompt", np.mean(metrics["2511_tail_clean"]), np.mean(metrics["2511_tail_prot"]), np.mean(metrics["2511_tail_cidr"])),
]

for cond, c_m, p_m, cdr in summary_table:
    lines.append(f"{cond:<40} | {c_m:<12.4f} | {p_m:<12.4f} | {cdr:<10.2f}%")
lines.append("="*85)

out_text = "\n".join(lines)
print(out_text)
with open("/tmp/benchmark_results.txt", "w") as f:
    f.write(out_text)
