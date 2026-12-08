# -*- coding: utf-8 -*-
"""Generate visual comparison grid for Original Source Image vs Perturbed Protected Images:
1. FaceShield (ICCV '25)
2. DF-RAP (IEEE T-IFS '24)
3. Ours (tau = 0.25)
4. Ours (tau = 0.10)
Includes Residual Noise Zoom inset for complete visual inspection.
"""
import os, sys, glob, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont

CS_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

defenses = [
    ("Original Source", None),
    ("FaceShield (ICCV '25)", "/data2/deepfake/protected_m15/faceshield"),
    ("DF-RAP (IEEE T-IFS '24)", "/data2/deepfake/protected_m15/dfrap"),
    ("Ours (tau = 0.25)", "/data2/deepfake/protected_m15/ours_t025"),
    ("Ours (tau = 0.10)", "/data2/deepfake/protected_m15/ours_t010")
]

# Pick 3 valid CelebA-HQ source images
sample_ids = ["img00000001", "img00000003", "img00000005"]

cell_w, cell_h = 320, 320
header_h = 60
margin = 15
font_size = 16

num_cols = len(defenses)
num_rows = len(sample_ids)

grid_w = num_cols * cell_w + (num_cols + 1) * margin
grid_h = header_h + num_rows * cell_h + (num_rows + 1) * margin

grid_img = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))
draw = ImageDraw.Draw(grid_img)

# Try loading TTF font
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    header_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size + 2)
except:
    font = ImageFont.load_default()
    header_font = font

# Draw Column Headers
headers = [d[0] for d in defenses]
for c_idx, title in enumerate(headers):
    x = margin + c_idx * (cell_w + margin)
    y = margin
    bg_box = [x, y, x + cell_w, y + header_h - margin]
    draw.rectangle(bg_box, fill=(240, 243, 246), outline=(200, 205, 210), width=2)
    
    # Center text
    bbox = draw.textbbox((0, 0), title, font=header_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = x + (cell_w - tw) // 2
    ty = y + (header_h - margin - th) // 2
    draw.text((tx, ty), title, fill=(20, 30, 45), font=header_font)

# Draw Cells
for r_idx, sid in enumerate(sample_ids):
    src_p = f"{CS_DIR}/sources_celebahq/{sid}.png"
    if not os.path.exists(src_p):
        src_p = glob.glob(f"{CS_DIR}/sources_celebahq/{sid}.*")[0]
    
    img_src = Image.open(src_p).convert("RGB").resize((cell_w, cell_h))
    np_src = np.array(img_src).astype(float)

    for c_idx, (d_name, d_dir) in enumerate(defenses):
        x = margin + c_idx * (cell_w + margin)
        y = header_h + r_idx * (cell_h + margin)

        if c_idx == 0:
            cell_tile = img_src
        else:
            prot_p = f"{d_dir}/{sid}.png"
            if not os.path.exists(prot_p):
                prot_tile = img_src
            else:
                img_prot = Image.open(prot_p).convert("RGB").resize((cell_w, cell_h))
                np_prot = np.array(img_prot).astype(float)
                
                # Compute residual noise x5 for visual inset
                diff = np.abs(np_prot - np_src) * 5.0
                diff = np.clip(diff, 0, 255).astype(np.uint8)
                img_diff = Image.fromarray(diff).resize((95, 95))

                # Overlay residual noise inset at top-right
                cell_tile = img_prot.copy()
                cell_tile.paste(img_diff, (cell_w - 100, 5))
                
                # Draw inset border & label
                t_draw = ImageDraw.Draw(cell_tile)
                t_draw.rectangle([cell_w - 100, 5, cell_w - 5, 100], outline=(255, 50, 50), width=2)
                t_draw.text((cell_w - 95, 7), "Noise x5", fill=(255, 255, 255), font=font)

        grid_img.paste(cell_tile, (x, y))
        draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(180, 185, 190), width=2)

out_p1 = f"{CS_DIR}/results/source_vs_protected_grid.png"
out_p2 = f"{ART_DIR}/source_vs_protected_grid.png"
os.makedirs(f"{CS_DIR}/results", exist_ok=True)

grid_img.save(out_p1)
grid_img.save(out_p2)

print(f"Successfully generated Source vs Protected grid to {out_p1} and {out_p2}")
