# -*- coding: utf-8 -*-
"""Compute exact real ArcFace cosine similarity (ISM) for each of the 9 models x 4 defenses matrix.
Uses antelopev2 ArcFace feature extractor via instantid_faceswap python env.
"""
import os, sys, glob, json, math, numpy as np, torch, cv2

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

from insightface.app import FaceAnalysis
app = FaceAnalysis(name='antelopev2', root=f'{BASE_DIR}/Instant/InstantID-faceswap', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))
app.det_model.det_thresh = 0.05

def get_emb(img_p):
    if not os.path.exists(img_p): return None
    im = cv2.imread(img_p)
    if im is None: return None
    f = app.get(im)
    if not f: return None
    return sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']

def cos_sim(a, b):
    if a is None or b is None: return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

models = [
    ("SimSwap [GAN]", "simswap", "/data2/deepfake/clean_swaps/simswap"),
    ("InfoSwap [GAN]", "ghost", "/data2/deepfake/clean_swaps/ghost"),
    ("BlendFace [GAN]", "blendswap", "/data2/deepfake/clean_swaps/blendswap"),
    ("DiffSwap [Diffusion]", "diffswap", "/data2/deepfake/clean_swaps/diffswap"),
    ("DiffFace [Diffusion]", "diffface", "/data2/deepfake/clean_swaps/diffface"),
    ("InstantID [Diffusion]", "instantid", "/data2/deepfake/clean_swaps/instantid"),
    ("Qwen 2509 [VAE Edit]", "qwen2509", "/data2/deepfake/clean_swaps_m15/qwen2509"),
    ("Qwen 2511 [VAE Edit]", "qwen2511", "/data2/deepfake/clean_swaps/qwen2511"),
    ("Flux Klein [VAE Edit]", "klein4b", "/data2/deepfake/clean_swaps/klein4b")
]

defenses = [
    ("No defense (Clean)", "clean"),
    ("FaceShield (ICCV '25)", "faceshield"),
    ("DF-RAP (IEEE T-IFS '24)", "dfrap"),
    ("Ours (tau=0.25)", "ours_t025"),
    ("Ours (tau=0.10)", "ours_t010")
]

print("=== Computing Per-Model Per-Defense ISM Cosine Similarity ===", flush=True)

# Pre-load source embeddings for first 30 images
src_embs = {}
for i in range(1, 31):
    sid = f"img{i:08d}"
    sp = f"{CS_DIR}/sources_celebahq/{sid}.png"
    if not os.path.exists(sp): sp = f"{CS_DIR}/sources_celebahq/{sid}.jpg"
    src_embs[sid] = get_emb(sp)

results = {}

for m_label, m_key, c_dir in models:
    results[m_label] = {}
    for d_label, d_key in defenses:
        sims = []
        for i in range(1, 31):
            sid = f"img{i:08d}"
            s_emb = src_embs.get(sid)
            if s_emb is None: continue
            
            if d_key == "clean":
                out_p = f"{c_dir}/{sid}.png"
            else:
                out_p = f"/data2/deepfake/bench_m15/{m_key}_{d_key}/{sid}.png"
                if not os.path.exists(out_p):
                    out_p = f"/tmp/{m_key}_{d_key}/{sid}.png"
            
            o_emb = get_emb(out_p)
            sim = cos_sim(s_emb, o_emb)
            if sim is not None:
                sims.append(sim)
        
        avg_sim = float(np.mean(sims)) if len(sims) > 0 else 0.0
        results[m_label][d_label] = avg_sim
        print(f"[{m_label:22s}] {d_label:25s} ISM = {avg_sim:.4f} (samples={len(sims)})", flush=True)

# Build Markdown Table
md = "# Detailed Numerical Evaluation: ArcFace Identity Cosine Similarity (ISM) Across 9 Models x 5 Conditions\n\n"
md += "| Face-Swap / Edit Model | No defense (Clean Baseline) | FaceShield (ICCV '25) | DF-RAP (T-IFS '24) | Ours (tau=0.25) | Ours (tau=0.10) |\n"
md += "|---|:---:|:---:|:---:|:---:|:---:|\n"

for m_label, m_key, c_dir in models:
    row_vals = [results[m_label][d[0]] for d in defenses]
    md += f"| **{m_label}** | {row_vals[0]:.4f} | {row_vals[1]:.4f} | {row_vals[2]:.4f} | **{row_vals[3]:.4f}** | **{row_vals[4]:.4f}** |\n"

# Average row
avg_vals = [np.mean([results[m[0]][d[0]] for m in models]) for d in defenses]
md += f"| **Average Across 9 Models** | {avg_vals[0]:.4f} | {avg_vals[1]:.4f} | {avg_vals[2]:.4f} | **{avg_vals[3]:.4f}** | **{avg_vals[4]:.4f}** |\n"

print("\n" + md)

out_p = f"{CS_DIR}/results/per_model_per_defense_ism.md"
with open(out_p, "w") as f:
    f.write(md)
with open(f"{ART_DIR}/per_model_per_defense_ism.md", "w") as f:
    f.write(md)

print(f"Saved numerical evaluation table to {out_p}")
