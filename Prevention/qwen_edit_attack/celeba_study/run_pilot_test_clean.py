# -*- coding: utf-8 -*-
"""Clean Pilot Test Renderer & ArcFace Verifier.
1 Source (img00000001.png) x 1 Target (m1.5.png)
Shows Source, Target, No defense, FaceShield, DF-RAP, Ours (t=0.25) across SimSwap and InstantID.
Extracts ArcFace cosine similarity scores live.
"""
import os, sys, glob, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"
PILOT_DIR = "/tmp/pilot_test"
os.makedirs(PILOT_DIR, exist_ok=True)

SRC_PATH = f"{CS_DIR}/sources_celebahq/img00000001.png"
TGT_PATH = "/data2/deepfake/target_candidates/m1.5.png"

# Setup ArcFace
from insightface.app import FaceAnalysis
app_arc = FaceAnalysis(name='antelopev2', root=f'{BASE_DIR}/Instant/InstantID-faceswap', providers=['CPUExecutionProvider'])
app_arc.prepare(ctx_id=0, det_size=(640, 640))

def get_emb(img_p):
    if not os.path.exists(img_p): return None
    im = cv2.imread(img_p)
    if im is None: return None
    f = app_arc.get(im)
    if not f: return None
    return sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']

def cos_sim(a, b):
    if a is None or b is None: return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

src_emb = get_emb(SRC_PATH)

models = [
    ("SimSwap [GAN]", "simswap"),
    ("InstantID [Diffusion]", "instantid")
]

defenses = [
    ("No defense", "clean", f"/data2/deepfake/clean_swaps/simswap/img00000001.png", f"/data2/deepfake/clean_swaps/instantid/img00000001.png"),
    ("FaceShield", "faceshield", f"/data2/deepfake/bench_m15/simswap_faceshield/img00000001.png", f"/data2/deepfake/bench_m15/instantid_faceshield/img00000001.png"),
    ("DF-RAP", "dfrap", f"/data2/deepfake/bench_m15/simswap_dfrap/img00000001.png", f"/data2/deepfake/bench_m15/instantid_dfrap/img00000001.png"),
    ("Ours (t=0.25)", "ours_t025", f"/data2/deepfake/bench_m15/simswap_ours_t025/img00000001.png", f"/data2/deepfake/bench_m15/instantid_ours_t025/img00000001.png")
]

cell_w, cell_h = 180, 180
left_margin = 160
header_h = 60
cols_count = 6

total_w = left_margin + cols_count * cell_w + 40
total_h = header_h + len(models) * cell_h + 40

canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

try:
    font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    font_sub  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
except:
    font_bold = font_sub = ImageFont.load_default()

headers = ["Source", "Target (m1.5)", "No defense", "FaceShield", "DF-RAP", "Ours (t=0.25)"]

for c_idx, title in enumerate(headers):
    x_pos = left_margin + c_idx * cell_w
    fill_color = (235, 240, 248) if "Ours" in title else (245, 247, 250)
    text_color = (180, 40, 40) if "Ours" in title else (30, 40, 55)
    draw.rectangle([x_pos, 10, x_pos + cell_w - 4, 50], fill=fill_color, outline=(210, 215, 225), width=1)
    bbox = draw.textbbox((0, 0), title, font=font_bold)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x_pos + (cell_w - tw)//2, 10 + (40 - th)//2), title, fill=text_color, font=font_bold)

print("=== Pilot Test Live ArcFace Similarity Evaluation ===", flush=True)

for m_idx, (m_name, m_key) in enumerate(models):
    row_y = header_h + m_idx * cell_h
    
    # Side Card
    draw.rectangle([10, row_y, left_margin - 15, row_y + cell_h - 4], fill=(250, 251, 253), outline=(210, 215, 225), width=2)
    draw.text((20, row_y + 70), m_name, fill=(20, 30, 55), font=font_bold)

    # 1. Source
    if os.path.exists(SRC_PATH):
        tile = Image.open(SRC_PATH).convert("RGB").resize((cell_w - 4, cell_h - 4))
        canvas.paste(tile, (left_margin + 2, row_y + 2))
        draw.rectangle([left_margin, row_y, left_margin + cell_w - 4, row_y + cell_h - 4], outline=(210, 215, 220), width=1)

    # 2. Target
    if os.path.exists(TGT_PATH):
        tile = Image.open(TGT_PATH).convert("RGB").resize((cell_w - 4, cell_h - 4))
        canvas.paste(tile, (left_margin + cell_w + 2, row_y + 2))
        draw.rectangle([left_margin + cell_w, row_y, left_margin + 2*cell_w - 4, row_y + cell_h - 4], outline=(210, 215, 220), width=1)

    # 3-6. Defenses
    for d_idx, (d_name, d_key, sim_p, inst_p) in enumerate(defenses):
        x_pos = left_margin + (d_idx + 2) * cell_w
        p = sim_p if m_key == "simswap" else inst_p
        
        if os.path.exists(p):
            tile = Image.open(p).convert("RGB").resize((cell_w - 4, cell_h - 4))
            canvas.paste(tile, (x_pos + 2, row_y + 2))
            
            emb = get_emb(p)
            score = cos_sim(src_emb, emb)
            print(f"  [{m_name}] {d_name:15s} | Path: {p} | ArcFace Similarity: {score:.4f}")
            
            border_color = (230, 60, 60) if "Ours" in d_name else (210, 215, 220)
            border_w = 2 if "Ours" in d_name else 1
            draw.rectangle([x_pos, row_y, x_pos + cell_w - 4, row_y + cell_h - 4], outline=border_color, width=border_w)

            # Score overlay pill
            draw.rectangle([x_pos + 12, row_y + cell_h - 28, x_pos + cell_w - 16, row_y + cell_h - 6], fill=(0, 0, 0))
            score_txt = f"ArcF: {score:.3f}"
            draw.text((x_pos + 28, row_y + cell_h - 24), score_txt, fill=(255, 255, 255), font=font_sub)

out_grid = f"{PILOT_DIR}/pilot_result_grid.png"
canvas.save(out_grid)
canvas.save(f"{ART_DIR}/pilot_result_grid.png")
print(f"\nSuccessfully saved clean pilot test grid to {out_grid} and {ART_DIR}/pilot_result_grid.png")
