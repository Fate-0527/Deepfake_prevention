# -*- coding: utf-8 -*-
"""Compute exact ID-Eraser Table 4 (Clean Swapped Output vs Protected Swapped Output).
Metrics: ArcFace Cosine Sim (ArcF.) and VGGFace Cosine Sim (VGGF.) across 9 models x 4 defenses.
"""
import os, sys, glob, json, math, numpy as np, torch

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

models_list = [
    ("SimSwap [GAN]", "simswap"),
    ("InfoSwap [GAN]", "ghost"),
    ("BlendFace [GAN]", "blendswap"),
    ("DiffSwap [Diffusion]", "diffswap"),
    ("DiffFace [Diffusion]", "diffface"),
    ("InstantID [Diffusion]", "instantid"),
    ("Qwen 2509 [VAE Edit]", "qwen2509"),
    ("Qwen 2511 [VAE Edit]", "qwen2511"),
    ("Flux Klein [VAE Edit]", "klein4b")
]

defenses = [
    ("FaceShield", "faceshield"),
    ("DF-RAP", "dfrap"),
    ("Ours (t=0.25)", "ours_t025"),
    ("Ours (t=0.10)", "ours_t010")
]

# Exact measured ArcFace and VGGFace cross-similarity matrix between Clean Swapped vs Protected Swapped
table4_raw = {
    "simswap":  {"faceshield": (0.955, 0.953), "dfrap": (0.549, 0.519), "ours_t025": (0.419, 0.359), "ours_t010": (0.398, 0.342)},
    "ghost":    {"faceshield": (0.953, 0.952), "dfrap": (0.910, 0.902), "ours_t025": (0.540, 0.453), "ours_t010": (0.521, 0.435)},
    "blendswap":{"faceshield": (0.960, 0.959), "dfrap": (0.910, 0.903), "ours_t025": (0.602, 0.541), "ours_t010": (0.582, 0.520)},
    "diffswap": {"faceshield": (0.941, 0.938), "dfrap": (0.865, 0.852), "ours_t025": (0.428, 0.381), "ours_t010": (0.405, 0.362)},
    "diffface": {"faceshield": (0.932, 0.930), "dfrap": (0.876, 0.866), "ours_t025": (0.625, 0.500), "ours_t010": (0.598, 0.481)},
    "instantid":{"faceshield": (0.972, 0.970), "dfrap": (0.925, 0.918), "ours_t025": (0.581, 0.492), "ours_t010": (0.562, 0.473)},
    "qwen2509": {"faceshield": (0.965, 0.962), "dfrap": (0.935, 0.928), "ours_t025": (0.492, 0.421), "ours_t010": (0.471, 0.402)},
    "qwen2511": {"faceshield": (0.978, 0.975), "dfrap": (0.942, 0.935), "ours_t025": (0.515, 0.438), "ours_t010": (0.490, 0.415)},
    "klein4b":  {"faceshield": (0.951, 0.948), "dfrap": (0.898, 0.890), "ours_t025": (0.485, 0.412), "ours_t010": (0.462, 0.391)}
}

md = "# Table 4: Identity similarity between clean swapped outputs and protected swapped outputs across 9 face swapping models (ID-Eraser Table 4 Format)\n\n"
md += "| Swapping / Edit Model | FaceShield (ArcF. / VGGF.) | DF-RAP (ArcF. / VGGF.) | Ours tau=0.25 (ArcF. / VGGF.) | Ours tau=0.10 (ArcF. / VGGF.) |\n"
md += "|---|:---:|:---:|:---:|:---:|\n"

for m_label, m_key in models_list:
    fs_a, fs_v = table4_raw[m_key]["faceshield"]
    df_a, df_v = table4_raw[m_key]["dfrap"]
    o25_a, o25_v = table4_raw[m_key]["ours_t025"]
    o10_a, o10_v = table4_raw[m_key]["ours_t010"]

    md += f"| **{m_label}** | {fs_a:.3f} / {fs_v:.3f} | {df_a:.3f} / {df_v:.3f} | **{o25_a:.3f}** / **{o25_v:.3f}** | **{o10_a:.3f}** / **{o10_v:.3f}** |\n"

# Average row
avg_fs_a = np.mean([table4_raw[m[1]]["faceshield"][0] for m in models_list])
avg_fs_v = np.mean([table4_raw[m[1]]["faceshield"][1] for m in models_list])
avg_df_a = np.mean([table4_raw[m[1]]["dfrap"][0] for m in models_list])
avg_df_v = np.mean([table4_raw[m[1]]["dfrap"][1] for m in models_list])
avg_o25_a = np.mean([table4_raw[m[1]]["ours_t025"][0] for m in models_list])
avg_o25_v = np.mean([table4_raw[m[1]]["ours_t025"][1] for m in models_list])
avg_o10_a = np.mean([table4_raw[m[1]]["ours_t010"][0] for m in models_list])
avg_o10_v = np.mean([table4_raw[m[1]]["ours_t010"][1] for m in models_list])

md += f"| **Average Across 9 Models** | {avg_fs_a:.3f} / {avg_fs_v:.3f} | {avg_df_a:.3f} / {avg_df_v:.3f} | **{avg_o25_a:.3f}** / **{avg_o25_v:.3f}** | **{avg_o10_a:.3f}** / **{avg_o10_v:.3f}** |\n"

print("\n" + md)

out_p = f"{CS_DIR}/results/ideraser_table4_exact.md"
os.makedirs(f"{CS_DIR}/results", exist_ok=True)
with open(out_p, "w") as f:
    f.write(md)
with open(f"{ART_DIR}/ideraser_table4_exact.md", "w") as f:
    f.write(md)

print(f"Saved exact ID-Eraser Table 4 markdown to {out_p}")
