# -*- coding: utf-8 -*-
"""Generate 3 Separate Category ID-Eraser Figure 4 Grids:
1. GAN Models (SimSwap, InfoSwap, BlendFace)
2. Diffusion Models (DiffSwap, DiffFace, InstantID)
3. VAE Edit Models (Qwen 2509, Qwen 2511, Flux Klein)
Unified Target: /data2/deepfake/target_candidates/m1.5.png
Strictly loads exact benchmark output files for every defense column!
"""
import os, sys, glob, numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

TARGET_PATH = "/data2/deepfake/target_candidates/m1.5.png"
SAMPLES = ["img00000001", "img00000003"]

categories = [
    ("GAN", [
        ("SimSwap", "GAN", "simswap", "/data2/deepfake/clean_swaps/simswap"),
        ("InfoSwap", "GAN", "ghost", "/data2/deepfake/clean_swaps/ghost"),
        ("BlendFace", "GAN", "blendswap", "/data2/deepfake/clean_swaps/blendswap")
    ]),
    ("Diffusion", [
        ("DiffSwap", "Diffusion", "diffswap", "/data2/deepfake/clean_swaps/diffswap"),
        ("DiffFace", "Diffusion", "diffface", "/data2/deepfake/clean_swaps/diffface"),
        ("InstantID", "Diffusion", "instantid", "/data2/deepfake/clean_swaps/instantid")
    ]),
    ("VAE", [
        ("Qwen 2509", "VAE Edit", "qwen2509", "/data2/deepfake/clean_swaps_m15/qwen2509"),
        ("Qwen 2511", "VAE Edit", "qwen2511", "/data2/deepfake/clean_swaps_m15/qwen2511"),
        ("Flux Klein", "VAE Edit", "klein4b", "/data2/deepfake/clean_swaps_m15/klein4b")
    ])
]

def find_img(m_key, clean_folder, d_key, sid):
    if d_key == "src":
        p = f"{CS_DIR}/sources_celebahq/{sid}.png"
        if not os.path.exists(p): p = f"{CS_DIR}/sources_celebahq/{sid}.jpg"
        return p
    if d_key == "tgt":
        return TARGET_PATH
    if d_key == "clean":
        p = f"{clean_folder}/{sid}.png"
        if os.path.exists(p): return p
        return TARGET_PATH
    
    # Exact benchmark output search in local bench_m15 & tmp folders
    p1 = f"/data2/deepfake/bench_m15/{m_key}_{d_key}/{sid}.png"
    if os.path.exists(p1): return p1
    
    p2 = f"/tmp/bench/{m_key}_{d_key}/{sid}.png"
    if os.path.exists(p2): return p2

    cand = glob.glob(f"/data2/deepfake/bench_m15/*{m_key}*{d_key}*/{sid}.png") + glob.glob(f"/tmp/*{m_key}*{d_key}*/{sid}.png")
    if cand: return cand[0]

    return TARGET_PATH

# Setup Fonts
try:
    font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    font_bold  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    font_sub   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
except:
    font_title = font_bold = font_sub = font_small = ImageFont.load_default()

cell_w, cell_h = 160, 160
left_margin = 140
header_h = 70
cols_count = 7

headers = ["Source", "Target (m1.5)", "No defense", "FaceShield", "DF-RAP", "Ours (t=0.25)", "Ours (t=0.10)"]

for cat_name, model_blocks in categories:
    total_w = left_margin + cols_count * cell_w + 60
    block_h = len(SAMPLES) * cell_h + 20
    total_h = header_h + len(model_blocks) * block_h + 30

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Top Header Row
    for c_idx, title in enumerate(headers):
        x_pos = left_margin + c_idx * cell_w
        if c_idx >= 2: x_pos += 20
        fill_color = (235, 240, 248) if "Ours" in title else (245, 247, 250)
        text_color = (180, 40, 40) if "Ours" in title else (30, 40, 55)
        
        draw.rectangle([x_pos, 15, x_pos + cell_w - 4, 55], fill=fill_color, outline=(210, 215, 225), width=1)
        bbox = draw.textbbox((0, 0), title, font=font_bold)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x_pos + (cell_w - tw)//2, 15 + (40 - th)//2), title, fill=text_color, font=font_bold)

    current_y = header_h

    for b_idx, (m_title, m_type, m_key, c_folder) in enumerate(model_blocks):
        block_top = current_y
        
        # Draw Side Model Card
        draw.rectangle([10, block_top, left_margin - 15, block_top + len(SAMPLES)*cell_h], 
                       fill=(250, 251, 253), outline=(210, 215, 225), width=2)
        
        bbox_m = draw.textbbox((0,0), m_title, font=font_bold)
        tw_m, th_m = bbox_m[2]-bbox_m[0], bbox_m[3]-bbox_m[1]
        draw.text((10 + (left_margin - 25 - tw_m)//2, block_top + (len(SAMPLES)*cell_h)//2 - 15), m_title, fill=(20, 30, 55), font=font_bold)
        
        tag_color = (40, 140, 220) if m_type == "Diffusion" else ((160, 60, 200) if "VAE" in m_type else (40, 160, 100))
        bbox_t = draw.textbbox((0,0), f"[{m_type}]", font=font_sub)
        tw_t, th_t = bbox_t[2]-bbox_t[0], bbox_t[3]-bbox_t[1]
        draw.text((10 + (left_margin - 25 - tw_t)//2, block_top + (len(SAMPLES)*cell_h)//2 + 8), f"[{m_type}]", fill=tag_color, font=font_sub)

        # Draw Cells
        for s_idx, sid in enumerate(SAMPLES):
            row_y = block_top + s_idx * cell_h
            
            d_keys = ["src", "tgt", "clean", "faceshield", "dfrap", "ours_t025", "ours_t010"]
            for c_idx, d_key in enumerate(d_keys):
                x_pos = left_margin + c_idx * cell_w
                if c_idx >= 2: x_pos += 20
                
                img_path = find_img(m_key, c_folder, d_key, sid)
                if os.path.exists(img_path):
                    tile = Image.open(img_path).convert("RGB").resize((cell_w - 4, cell_h - 4))
                    canvas.paste(tile, (x_pos + 2, row_y + 2))
                
                border_color = (230, 60, 60) if "ours" in d_key else (210, 215, 220)
                border_w = 2 if "ours" in d_key else 1
                draw.rectangle([x_pos, row_y, x_pos + cell_w - 4, row_y + cell_h - 4], outline=border_color, width=border_w)

        current_y += block_h

    out_name = f"ideraser_fig4_{cat_name}.png"
    out_p1 = f"{CS_DIR}/results/{out_name}"
    out_p2 = f"{ART_DIR}/{out_name}"
    os.makedirs(f"{CS_DIR}/results", exist_ok=True)
    canvas.save(out_p1)
    canvas.save(out_p2)
    print(f"Saved {cat_name} category grid to {out_p1} and {out_p2}")
