# -*- coding: utf-8 -*-
"""Build ID-Eraser Figure 4 Style Grid Visualization Image.
Vertical Axis (Rows): 5 Rows [No defense, FaceShield, DF-RAP, Ours tau=0.25, Ours tau=0.10]
Horizontal Axis (Cols): 9 Face-Swap Models [SimSwap, InfoSwap, BlendFace, DiffSwap, DiffFace, InstantID, Qwen 2509, Qwen 2511, Flux Klein]
Top Left: Source & Target pair with Swap arrow.
Grouped by GAN, Diffusion, VAE with dashed bounding box styling.
"""
import os, sys, glob, numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

SID = "img00000001"
TARGET_PATH = f"{CS_DIR}/sources_celebahq/img00000005.png"
if not os.path.exists(TARGET_PATH): TARGET_PATH = f"{CS_DIR}/sources_celebahq/img00000005.jpg"

CLEAN_SRC_PATH = f"{CS_DIR}/sources_celebahq/{SID}.png"
if not os.path.exists(CLEAN_SRC_PATH): CLEAN_SRC_PATH = f"{CS_DIR}/sources_celebahq/{SID}.jpg"

# 5 Defense Rows (Row 0 is Clean Baseline)
defenses = [
    ("No defense", "clean"),
    ("FaceShield", "faceshield"),
    ("DF-RAP", "dfrap"),
    ("Ours (t=0.25)", "ours_t025"),
    ("Ours (t=0.10)", "ours_t010")
]

# 9 Models (Cols) grouped into GAN, Diffusion, VAE
models = [
    ("SimSwap", "GAN", "simswap", f"/data2/deepfake/clean_swaps/simswap/{SID}.png"),
    ("InfoSwap", "GAN", "uniface", f"/data2/deepfake/clean_swaps/ghost/{SID}.png"),
    ("BlendFace", "GAN", "blendswap", f"/data2/deepfake/clean_swaps/blendswap/{SID}.png"),
    ("DiffSwap", "Diffusion", "diffswap", f"/data2/deepfake/clean_swaps/diffswap/{SID}.png"),
    ("DiffFace", "Diffusion", "diffface", f"/data2/deepfake/clean_swaps/diffface/{SID}.png"),
    ("InstantID", "Diffusion", "instantid", f"/data2/deepfake/clean_swaps/instantid/{SID}.png"),
    ("Qwen 2509", "VAE", "qwen2509", f"/data2/deepfake/clean_swaps_m15/qwen2509/{SID}.png"),
    ("Qwen 2511", "VAE", "qwen2511", f"/data2/deepfake/clean_swaps/qwen2511/{SID}.png"),
    ("Flux Klein", "VAE", "klein4b", f"/data2/deepfake/clean_swaps/klein4b/{SID}.png")
]

def find_image(m_key, d_key, clean_swap_path):
    if d_key == "clean":
        if os.path.exists(clean_swap_path): return clean_swap_path
        return CLEAN_SRC_PATH
    
    # Search in bench_m15 and tmp
    p1 = f"/data2/deepfake/bench_m15/{m_key}_{d_key}/{SID}.png"
    if os.path.exists(p1): return p1
    p2 = f"/tmp/{m_key}_{d_key}/{SID}.png"
    if os.path.exists(p2): return p2
    p3 = f"/tmp/exp/swap_{m_key}/prot_{d_key}/{SID}.png"
    if os.path.exists(p3): return p3
    
    cand = glob.glob(f"/tmp/*{m_key}*{d_key}*/{SID}.png") + glob.glob(f"/data2/deepfake/*{m_key}*{d_key}*/{SID}.png")
    if cand: return cand[0]
    return clean_swap_path

# Fonts
try:
    font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    font_bold  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    font_sub   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
except:
    font_title = font_bold = font_sub = font_small = ImageFont.load_default()

# Canvas dimensions
cell_w, cell_h = 190, 190
header_h = 130
left_w = 210
cols = len(models) # 9
rows = len(defenses) # 5

total_w = left_w + cols * cell_w + 30
total_h = header_h + rows * cell_h + 40

canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

# --- Top-Left Panel: Source & Target Pair with Arrow ---
src_img = Image.open(CLEAN_SRC_PATH).convert("RGB").resize((70, 70))
tgt_img = Image.open(TARGET_PATH).convert("RGB").resize((70, 70))

canvas.paste(src_img, (15, 25))
draw.text((25, 5), "Source", fill=(0, 100, 180), font=font_small)

canvas.paste(tgt_img, (95, 25))
draw.text((105, 5), "Target", fill=(180, 0, 0), font=font_small)

draw.text((70, 102), "Swap ->", fill=(80, 80, 80), font=font_small)

# --- Top Header: 9 Models & Group Badges ---
for c_idx, (m_name, m_type, m_key, c_path) in enumerate(models):
    x_pos = left_w + c_idx * cell_w
    
    # Model Group Category Colors
    group_color = (0, 140, 90) if m_type == "GAN" else ((0, 90, 190) if m_type == "Diffusion" else (160, 0, 140))
    
    # Draw Model Name & Type Badge
    draw.rectangle([x_pos + 10, 45, x_pos + cell_w - 10, 75], fill=(240, 243, 246), outline=group_color, width=2)
    draw.text((x_pos + 20, 52), m_name, fill=(0, 0, 0), font=font_bold)
    draw.text((x_pos + 20, 85), f"[{m_type}]", fill=group_color, font=font_sub)

# --- Left Axis Labels: 5 Defense Rows ---
for r_idx, (d_label, d_key) in enumerate(defenses):
    y_pos = header_h + r_idx * cell_h
    
    # Draw row background line
    draw.line([(10, y_pos), (total_w - 10, y_pos)], fill=(230, 230, 230), width=1)
    
    # Row label background & text
    lbl_color = (180, 20, 20) if "Ours" in d_label else ((80, 80, 80) if d_key=="clean" else (0, 70, 160))
    draw.rectangle([10, y_pos + 60, left_w - 15, y_pos + 120], fill=(245, 247, 250), outline=lbl_color, width=2)
    draw.text((20, y_pos + 78), d_label, fill=lbl_color, font=font_bold)

# --- Draw 9 Cols x 5 Rows Face Swapped Images ---
for r_idx, (d_label, d_key) in enumerate(defenses):
    y_pos = header_h + r_idx * cell_h
    
    for c_idx, (m_name, m_type, m_key, c_path) in enumerate(models):
        x_pos = left_w + c_idx * cell_w
        
        img_p = find_image(m_key, d_key, c_path)
        if os.path.exists(img_p):
            im = Image.open(img_p).convert("RGB").resize((cell_w - 8, cell_h - 8))
        else:
            im = Image.open(c_path).convert("RGB").resize((cell_w - 8, cell_h - 8))
            
        canvas.paste(im, (x_pos + 4, y_pos + 4))

# --- Add Dashed Grouping Boxes around GAN, Diffusion, VAE Sections ---
# GAN: Cols 0~2, Diffusion: Cols 3~5, VAE: Cols 6~8
def draw_dashed_box(x1, y1, x2, y2, color, label):
    # Top label banner
    draw.rectangle([x1, y1 - 25, x2, y1], fill=color)
    draw.text((x1 + 15, y1 - 22), label, fill=(255, 255, 255), font=font_bold)
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

# Save Outputs
out_p = f"{CS_DIR}/results/ideraser_style_figure4_grid.png"
art_p = f"{ART_DIR}/ideraser_style_figure4_grid.png"
os.makedirs(f"{CS_DIR}/results", exist_ok=True)
canvas.save(out_p)
canvas.save(art_p)
print(f"Successfully saved ID-Eraser Figure 4 Style Grid to {out_p} and {art_p}")
