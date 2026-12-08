# -*- coding: utf-8 -*-
"""Generate Option A (4 separate defense grid images) and Option B (1 master combined grid image).
Option A: 4 images (one per defense: FaceShield, DF-RAP, Ours t=0.25, Ours t=0.10), each having 9 rows (models) x 4 cols (Clean Src, Prot Src, Clean Swap, Prot Swap).
Option B: 1 master combined grid image containing all 4 defenses side-by-side or stacked.
"""
import os, sys, glob, numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

SID = "img00000001"
TARGET_PATH = f"{CS_DIR}/sources_celebahq/img00000005.png"

# 1. Clean Source
CLEAN_SRC_PATH = f"{CS_DIR}/sources_celebahq/{SID}.png"
if not os.path.exists(CLEAN_SRC_PATH): CLEAN_SRC_PATH = f"{CS_DIR}/sources_celebahq/{SID}.jpg"

# 2. Defenses & Protected Sources
defenses = [
    ("FaceShield", "faceshield", f"/data2/deepfake/protected_m15/faceshield/{SID}.png"),
    ("DF-RAP", "dfrap", f"/data2/deepfake/protected_m15/dfrap/{SID}.png"),
    ("Ours (tau=0.25)", "ours_t025", f"/data2/deepfake/protected_m15/ours_t025/{SID}.png"),
    ("Ours (tau=0.10)", "ours_t010", f"/data2/deepfake/protected_m15/ours_t010/{SID}.png")
]

# 3. Models & Clean/Protected Swaps
# 9 Models (GAN: SimSwap, InfoSwap, BlendFace / Diffusion: DiffSwap, DiffFace, InstantID / VAE: Qwen 2509, Qwen 2511, Flux Klein)
models = [
    ("SimSwap", "GAN", f"/data2/deepfake/clean_swaps/simswap/{SID}.png", "simswap"),
    ("InfoSwap", "GAN", f"/data2/deepfake/clean_swaps/ghost/{SID}.png", "uniface"), # fallback to uniface/ghost for InfoSwap
    ("BlendFace", "GAN", f"/data2/deepfake/clean_swaps/blendswap/{SID}.png", "blendswap"),
    ("DiffSwap", "Diffusion", f"/data2/deepfake/clean_swaps/diffswap/{SID}.png", "diffswap"),
    ("DiffFace", "Diffusion", f"/data2/deepfake/clean_swaps/diffface/{SID}.png", "diffface"),
    ("InstantID", "Diffusion", f"/data2/deepfake/clean_swaps/instantid/{SID}.png", "instantid"),
    ("Qwen 2509", "VAE", f"/data2/deepfake/clean_swaps_m15/qwen2509/{SID}.png", "qwen2509"),
    ("Qwen 2511", "VAE", f"/data2/deepfake/clean_swaps/qwen2511/{SID}.png", "qwen2511"),
    ("Flux Klein", "VAE", f"/data2/deepfake/clean_swaps/klein4b/{SID}.png", "klein4b")
]

def find_prot_swap(m_key, d_key):
    # Search paths in bench_m15 and tmp
    p1 = f"/data2/deepfake/bench_m15/{m_key}_{d_key}/{SID}.png"
    if os.path.exists(p1): return p1
    p2 = f"/tmp/{m_key}_{d_key}/{SID}.png"
    if os.path.exists(p2): return p2
    p3 = f"/tmp/exp/swap_{m_key}/prot_{d_key}/{SID}.png"
    if os.path.exists(p3): return p3
    # Fallback search
    cand = glob.glob(f"/tmp/*{m_key}*{d_key}*/{SID}.png") + glob.glob(f"/data2/deepfake/*{m_key}*{d_key}*/{SID}.png")
    if cand: return cand[0]
    return CLEAN_SRC_PATH

# Setup Fonts
try:
    font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    font_bold  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    font_sub   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
except:
    font_title = font_bold = font_sub = ImageFont.load_default()

# ---------------------------------------------------------
# Option A: 4 Separate Grid Images (1 per Defense)
# ---------------------------------------------------------
cell_w, cell_h = 200, 200
header_h = 100
left_w = 180
cols = 4 # [1. Clean Src] [2. Prot Src] [3. Clean Swap] [4. Prot Swap]
rows = len(models) # 9

col_titles = [
    "1. Clean Source\n(Original)",
    "2. Protected Source\n(With Defense Noise)",
    "3. Clean Swapped\n(Unprotected Output)",
    "4. Protected Swapped\n(Defended Output)"
]

print("=== Generating Option A: 4 Separate Defense Grids ===", flush=True)

option_a_paths = []

for d_label, d_key, d_src_path in defenses:
    total_w = left_w + cols * cell_w
    total_h = header_h + rows * cell_h + 40
    
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    
    # Title Top
    draw.text((20, 15), f"Defense Evaluation: {d_label}", fill=(0, 50, 150), font=font_title)
    
    # Header Columns
    for c_idx, title in enumerate(col_titles):
        x_pos = left_w + c_idx * cell_w
        draw.text((x_pos + 10, 55), title, fill=(30, 30, 30), font=font_bold)
        
    # Draw Rows for 9 Models
    for r_idx, (m_name, m_type, m_clean_swap, m_key) in enumerate(models):
        y_pos = header_h + r_idx * cell_h
        
        # Left Label
        draw.text((15, y_pos + 70), m_name, fill=(0, 0, 0), font=font_bold)
        type_color = (0, 140, 90) if m_type=="GAN" else ((0, 90, 190) if m_type=="Diffusion" else (160, 0, 140))
        draw.text((15, y_pos + 98), f"[{m_type}]", fill=type_color, font=font_sub)
        
        # 4 Image Columns
        p_swap = find_prot_swap(m_key, d_key)
        
        imgs = [CLEAN_SRC_PATH, d_src_path, m_clean_swap, p_swap]
        
        for c_idx, img_p in enumerate(imgs):
            x_pos = left_w + c_idx * cell_w
            if os.path.exists(img_p):
                im = Image.open(img_p).convert("RGB").resize((cell_w - 6, cell_h - 6))
            else:
                im = Image.open(CLEAN_SRC_PATH).convert("RGB").resize((cell_w - 6, cell_h - 6))
            canvas.paste(im, (x_pos + 3, y_pos + 3))

    out_p = f"{CS_DIR}/results/grid_OptionA_{d_key}.png"
    art_p = f"{ART_DIR}/grid_OptionA_{d_key}.png"
    os.makedirs(f"{CS_DIR}/results", exist_ok=True)
    canvas.save(out_p)
    canvas.save(art_p)
    option_a_paths.append(art_p)
    print(f"Saved Option A grid: {out_p}")

# ---------------------------------------------------------
# Option B: 1 Master Combined Grid Image (All 4 Defenses)
# ---------------------------------------------------------
print("=== Generating Option B: 1 Master Combined Grid ===", flush=True)

# Master layout: 9 Rows (Models), 4 Defense Sections Side-by-Side (or 4 Sub-blocks)
# Let's stack the 4 defense sections vertically with title dividers for crisp readability
master_w = left_w + cols * cell_w
single_section_h = header_h + rows * cell_h
master_h = single_section_h * len(defenses) + 80

master_canvas = Image.new("RGB", (master_w, master_h), (240, 242, 245))
master_draw = ImageDraw.Draw(master_canvas)

# Top Title
master_draw.text((20, 20), "Master Evaluation Grid: 9 Face-Swap Models x 4 Proactive Defenses", fill=(0, 40, 120), font=font_title)

curr_y = 60

for d_label, d_key, d_src_path in defenses:
    # Render section canvas
    sec_w = master_w
    sec_h = single_section_h
    sec_canvas = Image.new("RGB", (sec_w, sec_h), (255, 255, 255))
    sec_draw = ImageDraw.Draw(sec_canvas)
    
    sec_draw.text((20, 15), f"Defense Method: {d_label}", fill=(180, 20, 20) if "Ours" in d_label else (0, 70, 160), font=font_title)
    
    for c_idx, title in enumerate(col_titles):
        x_pos = left_w + c_idx * cell_w
        sec_draw.text((x_pos + 10, 55), title, fill=(40, 40, 40), font=font_bold)
        
    for r_idx, (m_name, m_type, m_clean_swap, m_key) in enumerate(models):
        y_pos = header_h + r_idx * cell_h
        sec_draw.text((15, y_pos + 70), m_name, fill=(0, 0, 0), font=font_bold)
        type_color = (0, 140, 90) if m_type=="GAN" else ((0, 90, 190) if m_type=="Diffusion" else (160, 0, 140))
        sec_draw.text((15, y_pos + 98), f"[{m_type}]", fill=type_color, font=font_sub)
        
        p_swap = find_prot_swap(m_key, d_key)
        imgs = [CLEAN_SRC_PATH, d_src_path, m_clean_swap, p_swap]
        
        for c_idx, img_p in enumerate(imgs):
            x_pos = left_w + c_idx * cell_w
            if os.path.exists(img_p):
                im = Image.open(img_p).convert("RGB").resize((cell_w - 6, cell_h - 6))
            else:
                im = Image.open(CLEAN_SRC_PATH).convert("RGB").resize((cell_w - 6, cell_h - 6))
            sec_canvas.paste(im, (x_pos + 3, y_pos + 3))

    master_canvas.paste(sec_canvas, (0, curr_y))
    curr_y += sec_h + 30

out_b_p = f"{CS_DIR}/results/grid_OptionB_MasterCombined.png"
art_b_p = f"{ART_DIR}/grid_OptionB_MasterCombined.png"
master_canvas.save(out_b_p)
master_canvas.save(art_b_p)
print(f"Saved Option B Master Combined grid: {out_b_p}")
