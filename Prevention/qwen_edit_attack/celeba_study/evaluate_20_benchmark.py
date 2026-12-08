# -*- coding: utf-8 -*-
"""Calculates ArcFace ISM, CIDR, PSNR, SSIM for all 20 images and renders sample visual grid."""
import os, sys, glob, numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
import insightface
from insightface.app import FaceAnalysis

BASE_DIR = "/tmp/benchmark_20_exp"
DATA_DIR = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq"
all_sources = sorted([os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(('.png', '.jpg'))])[:20]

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

# Store per-image metrics
metrics = {
    "psnr": [],
    "ssim": [],
    "2509_v4_clean": [], "2509_v4_prot": [], "2509_v4_cidr": [],
    "2509_tail_clean": [], "2509_tail_prot": [], "2509_tail_cidr": [],
    "2511_v5_clean": [], "2511_v5_prot": [], "2511_v5_cidr": [],
    "2511_tail_clean": [], "2511_tail_prot": [], "2511_tail_cidr": [],
}

for src_p in all_sources:
    fname = os.path.basename(src_p)
    base_name = os.path.splitext(fname)[0]
    prot_p = f"{BASE_DIR}/protected/{base_name}_bounded_cw.png"
    
    # PSNR / SSIM of protection
    clean_im = np.array(Image.open(src_p).convert("RGB").resize((1024, 1024)))
    prot_im = np.array(Image.open(prot_p).convert("RGB"))
    metrics["psnr"].append(psnr(clean_im, prot_im))
    metrics["ssim"].append(ssim(clean_im, prot_im, channel_axis=2))
    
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

print("\n" + "="*85)
print("=== 20-IMAGE STATISTICAL BENCHMARK RESULTS ===")
print("="*85)
print(f"Protection Quality (N={len(metrics['psnr'])}):")
print(f"  * PSNR: {np.mean(metrics['psnr']):.2f} ± {np.std(metrics['psnr']):.2f} dB")
print(f"  * SSIM: {np.mean(metrics['ssim']):.4f} ± {np.std(metrics['ssim']):.4f}\n")

summary_table = [
    ("Qwen 2509 - Official V4 (h34d_sw4p)", np.mean(metrics["2509_v4_clean"]), np.mean(metrics["2509_v4_prot"]), np.mean(metrics["2509_v4_cidr"])),
    ("Qwen 2509 - Scene-Tailored Prompt", np.mean(metrics["2509_tail_clean"]), np.mean(metrics["2509_tail_prot"]), np.mean(metrics["2509_tail_cidr"])),
    ("Qwen 2511 - Official V5 (head_swap)", np.mean(metrics["2511_v5_clean"]), np.mean(metrics["2511_v5_prot"]), np.mean(metrics["2511_v5_cidr"])),
    ("Qwen 2511 - Scene-Tailored Prompt", np.mean(metrics["2511_tail_clean"]), np.mean(metrics["2511_tail_prot"]), np.mean(metrics["2511_tail_cidr"])),
]

print(f"{'Condition':<40} | {'Clean ISM':<12} | {'Prot ISM':<12} | {'CIDR (%)':<10}")
print("-" * 85)
for cond, c_m, p_m, cdr in summary_table:
    print(f"{cond:<40} | {c_m:<12.4f} | {p_m:<12.4f} | {cdr:<10.2f}%")
print("="*85)

# Render 4-sample grid (4 subjects x 6 columns)
grid_w, grid_h = 200, 200
cols = 6
rows = 4
margin_left = 140
header_top = 50

canvas = Image.new("RGB", (margin_left + cols * grid_w + 30, header_top + rows * grid_h + 30), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
except:
    font = font_small = ImageFont.load_default()

headers = [
    "Clean Source",
    "Protected (Ours)",
    "2509 Swap (Official)",
    "2509 Swap (Tailored)",
    "2511 Swap (Official)",
    "2511 Swap (Tailored)"
]

for c_idx, title in enumerate(headers):
    x_pos = margin_left + c_idx * grid_w
    draw.rectangle([x_pos + 2, 10, x_pos + grid_w - 4, 42], fill=(240, 244, 250), outline=(200, 210, 225), width=2)
    bbox = draw.textbbox((0, 0), title, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x_pos + (grid_w - tw)//2, 10 + (32 - th)//2), title, fill=(20, 35, 60), font=font)

sample_sources = all_sources[:4]
for r_idx, src_p in enumerate(sample_sources):
    fname = os.path.basename(src_p)
    base_name = os.path.splitext(fname)[0]
    prot_p = f"{BASE_DIR}/protected/{base_name}_bounded_cw.png"
    
    row_y = header_top + r_idx * grid_h
    draw.rectangle([10, row_y + 2, margin_left - 10, row_y + grid_h - 4], fill=(245, 248, 255), outline=(200, 210, 225), width=2)
    draw.text((20, row_y + 80), f"Subject {r_idx+1}", fill=(20, 35, 60), font=font)
    draw.text((20, row_y + 105), fname, fill=(100, 110, 130), font=font_small)
    
    ims = [
        Image.open(src_p).convert("RGB"),
        Image.open(prot_p).convert("RGB"),
        Image.open(f"{BASE_DIR}/swaps/2509_prot_v4_{base_name}.png").convert("RGB"),
        Image.open(f"{BASE_DIR}/swaps/2509_prot_tail_{base_name}.png").convert("RGB"),
        Image.open(f"{BASE_DIR}/swaps/2511_prot_v5_{base_name}.png").convert("RGB"),
        Image.open(f"{BASE_DIR}/swaps/2511_prot_tail_{base_name}.png").convert("RGB"),
    ]
    for c_idx, im in enumerate(ims):
        x_pos = margin_left + c_idx * grid_w
        canvas.paste(im.resize((grid_w - 6, grid_h - 6)), (x_pos + 3, row_y + 3))
        draw.rectangle([x_pos + 2, row_y + 2, x_pos + grid_w - 4, row_y + grid_h - 4], outline=(200, 205, 215), width=1)

grid_save_p = f"{BASE_DIR}/benchmark_20_summary_grid.png"
canvas.save(grid_save_p)
print(f"Summary visual grid saved to: {grid_save_p}")
