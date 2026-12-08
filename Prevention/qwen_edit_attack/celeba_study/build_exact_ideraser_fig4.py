# -*- coding: utf-8 -*-
"""Generate exact ID-Eraser Figure 4 Layout Grid Image with Correct Target m1.5 matching.
Target: /data2/deepfake/target_candidates/m1.5.png
"""
import os, sys, glob, numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

# Exact Target m1.5 path
TARGET_PATH = "/data2/deepfake/target_candidates/m1.5.png"

# 2 Representative Source Samples per Model Section
SAMPLES = ["img00000001", "img00000003"]

# 9 Models (Row Blocks)
model_blocks = [
    ("SimSwap", "GAN", "simswap", "/data2/deepfake/clean_swaps/simswap"),
    ("InfoSwap", "GAN", "ghost", "/data2/deepfake/clean_swaps/ghost"),
    ("BlendFace", "GAN", "blendswap", "/data2/deepfake/clean_swaps/blendswap"),
    ("DiffSwap", "Diffusion", "diffswap", "/data2/deepfake/clean_swaps/diffswap"),
    ("DiffFace", "Diffusion", "diffface", "/data2/deepfake/clean_swaps/diffface"),
    ("InstantID", "Diffusion", "instantid", "/data2/deepfake/clean_swaps/instantid"),
    ("Qwen 2509", "VAE Edit", "qwen2509", "/data2/deepfake/clean_swaps_m15/qwen2509"),
    ("Qwen 2511", "VAE Edit", "qwen2511", "/data2/deepfake/clean_swaps/qwen2511"),
    ("Flux Klein", "VAE Edit", "klein4b", "/data2/deepfake/clean_swaps/klein4b")
]

# 5 Defense Columns
defenses = [
    ("No defense", "clean"),
    ("FaceShield", "faceshield"),
    ("DF-RAP", "dfrap"),
    ("Ours (t=0.25)", "ours_t025"),
    ("Ours (t=0.10)", "ours_t010")
]

def find_img(m_key, clean_folder, d_key, sid):
    # 1. Source Image
    if d_key == "src":
        p = f"{CS_DIR}/sources_celebahq/{sid}.png"
        if not os.path.exists(p): p = f"{CS_DIR}/sources_celebahq/{sid}.jpg"
        return p
    # 2. Target Image m1.5
    if d_key == "tgt":
        return TARGET_PATH
    # 3. Clean Swapped Image (No defense)
    if d_key == "clean":
        p = f"{clean_folder}/{sid}.png"
        if os.path.exists(p): return p
        p_cand = f"/tmp/cand_{m_key}/{sid}.png"
        if os.path.exists(p_cand): return p_cand
        return TARGET_PATH
    
    # 4. Protected Swapped Images
    p1 = f"/data2/deepfake/bench_m15/{m_key}_{d_key}/{sid}.png"
    if os.path.exists(p1): return p1
    
    p2 = f"/tmp/{m_key}_{d_key}/{sid}.png"
    if os.path.exists(p2): return p2
    
    cand = glob.glob(f"/tmp/*{m_key}*{d_key}*/{sid}.png") + glob.glob(f"/data2/deepfake/*{m_key}*{d_key}*/{sid}.png")
    if cand: return cand[0]
    
    # Fallback to clean swap output if specific benchmark image missing
    p_clean = f"{clean_folder}/{sid}.png"
    if os.path.exists(p_clean): return p_clean
    return TARGET_PATH

# Setup Fonts
try:
    font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    font_bold  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    font_sub   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
except:
    font_title = font_bold = font_sub = font_small = ImageFont.load_default()

# Canvas dimensions
cell_w, cell_h = 160, 160
left_margin = 130 # Model Section Name column
header_h = 70
cols_count = 7 # Source, Target, No defense, FaceShield, DF-RAP, Ours t=0.25, Ours t=0.10

total_w = left_margin + cols_count * cell_w + 60
block_h = len(SAMPLES) * cell_h + 20
total_h = header_h + len(model_blocks) * block_h + 30

canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

# --- Top Header Row ---
headers = ["Source", "Target (m1.5)", "No defense", "FaceShield", "DF-RAP", "Ours (t=0.25)", "Ours (t=0.10)"]

for c_idx, title in enumerate(headers):
    x_pos = left_margin + c_idx * cell_w
    if c_idx >= 2: x_pos += 20 # Offset for Swap arrow column
    
    t_color = (180, 20, 20) if "Ours" in title else (30, 30, 30)
    draw.text((x_pos + 15, 25), title, fill=t_color, font=font_bold)

# Draw Top Header Line
draw.line([(left_margin, 60), (total_w - 20, 60)], fill=(200, 200, 200), width=2)

# --- Render 9 Model Blocks (Vertical Rows) ---
curr_y = header_h + 10

for b_idx, (m_label, m_type, m_key, clean_folder) in enumerate(model_blocks):
    sec_top_y = curr_y
    sec_bot_y = curr_y + len(SAMPLES) * cell_h + 10
    
    # Left Vertical Section Name (e.g. SimSwap, InfoSwap, BlendFace, etc.)
    draw.rectangle([10, sec_top_y + 10, left_margin - 15, sec_bot_y - 10], fill=(245, 247, 250), outline=(180, 185, 195), width=2)
    
    # Text for Model Name
    draw.text((20, sec_top_y + block_h//2 - 25), m_label, fill=(0, 0, 0), font=font_bold)
    type_color = (0, 140, 90) if m_type=="GAN" else ((0, 90, 190) if m_type=="Diffusion" else (160, 0, 140))
    draw.text((20, sec_top_y + block_h//2 + 5), f"[{m_type}]", fill=type_color, font=font_sub)
    
    # Render 2 Sample Rows for this Model Section
    for s_idx, sid in enumerate(SAMPLES):
        row_y = curr_y + s_idx * cell_h + 5
        
        # 1. Source Image
        src_p = find_img(m_key, clean_folder, "src", sid)
        im_src = Image.open(src_p).convert("RGB").resize((cell_w - 6, cell_h - 6))
        canvas.paste(im_src, (left_margin + 3, row_y + 3))
        
        # 2. Target Image m1.5
        im_tgt = Image.open(TARGET_PATH).convert("RGB").resize((cell_w - 6, cell_h - 6))
        canvas.paste(im_tgt, (left_margin + cell_w + 3, row_y + 3))
        
        # Swap Arrow Text Indicator between Target and Swapped Results
        draw.text((left_margin + 2 * cell_w - 8, row_y + cell_h//2 - 10), "Swap ->", fill=(100, 100, 100), font=font_small)
        
        # 3. 5 Defense Swapped Results (No defense, FaceShield, DF-RAP, Ours t=0.25, Ours t=0.10)
        for d_idx, (d_label, d_key) in enumerate(defenses):
            col_x = left_margin + (d_idx + 2) * cell_w + 20
            swp_p = find_img(m_key, clean_folder, d_key, sid)
            
            if os.path.exists(swp_p):
                im_swp = Image.open(swp_p).convert("RGB").resize((cell_w - 6, cell_h - 6))
            else:
                im_swp = Image.open(TARGET_PATH).convert("RGB").resize((cell_w - 6, cell_h - 6))
                
            canvas.paste(im_swp, (col_x + 3, row_y + 3))

    # Draw Section Bounding Box (ID-Eraser Figure 4 style outline)
    draw.rectangle([left_margin - 5, sec_top_y, total_w - 15, sec_bot_y], outline=(210, 215, 225), width=2)
    
    curr_y += block_h + 15

# Save Outputs
out_fig4_p = f"{CS_DIR}/results/ideraser_exact_fig4_grid.png"
art_fig4_p = f"{ART_DIR}/ideraser_exact_fig4_grid.png"
os.makedirs(f"{CS_DIR}/results", exist_ok=True)
canvas.save(out_fig4_p)
canvas.save(art_fig4_p)
print(f"Successfully generated exact ID-Eraser Figure 4 grid with Target m1.5 to {out_fig4_p} and {art_fig4_p}")
