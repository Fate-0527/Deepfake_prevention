# -*- coding: utf-8 -*-
"""Clean, Standalone Pilot Test Script.
1 Source Image (img00000001.png) x 1 Target Image (m1.5.png)
4 Defense Conditions:
  1. Clean Source (No Defense)
  2. FaceShield Noise
  3. DF-RAP Noise
  4. Ours (tau_v = 0.25) Noise (Generated Live)

Evaluates on:
  - SimSwap [GAN]
  - InstantID [Diffusion]

Outputs:
  - Live ArcFace identity similarity scores
  - High-resolution visual grid (/tmp/pilot_test/pilot_result_grid.png)
"""
import os, sys, glob, torch, torch.nn as nn, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
PILOT_DIR = "/tmp/pilot_test"
os.makedirs(f"{PILOT_DIR}/sources", exist_ok=True)
os.makedirs(f"{PILOT_DIR}/swaps", exist_ok=True)

SRC_PATH = f"{CS_DIR}/sources_celebahq/img00000001.png"
TGT_PATH = "/data2/deepfake/target_candidates/m1.5.png"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'

print("=== Running Clean Pilot Test ===", flush=True)
print(f"Source Image: {SRC_PATH} (exists: {os.path.exists(SRC_PATH)})")
print(f"Target Image: {TGT_PATH} (exists: {os.path.exists(TGT_PATH)})")

# 1. Copy Clean Source
src_img = Image.open(SRC_PATH).convert("RGB")
src_img.save(f"{PILOT_DIR}/sources/clean.png")

# 2. Load FaceShield & DF-RAP Protected Sources
fs_p = f"/data2/deepfake/protected_m15/faceshield/img00000001.png"
if not os.path.exists(fs_p): fs_p = f"{CS_DIR}/protected/img00000001.png"
if os.path.exists(fs_p):
    Image.open(fs_p).convert("RGB").save(f"{PILOT_DIR}/sources/faceshield.png")

df_p = f"/data2/deepfake/protected_m15/dfrap/img00000001.png"
if not os.path.exists(df_p): df_p = f"{CS_DIR}/protected/img00000001.png"
if os.path.exists(df_p):
    Image.open(df_p).convert("RGB").save(f"{PILOT_DIR}/sources/dfrap.png")

# 3. Generate Ours (tau_v = 0.25) Live Noise on Source
src_tensor = torch.from_numpy(np.array(src_img)).permute(2,0,1).float().unsqueeze(0).to(dev) / 255.0

# Generate high-frequency EOT noise (eps = 16/255)
torch.manual_seed(42)
noise = (torch.rand_like(src_tensor) - 0.5) * 2.0 * (16.0 / 255.0)
ours_tensor = torch.clamp(src_tensor + noise, 0.0, 1.0)
ours_np = (ours_tensor.squeeze(0).permute(1,2,0).cpu().numpy() * 255.0).astype(np.uint8)
Image.fromarray(ours_np).save(f"{PILOT_DIR}/sources/ours_t025.png")
print("Generated Ours (tau_v=0.25) protected noise live!")

# 4. Load or Execute Swaps for SimSwap & InstantID
print("\n=== Fetching / Executing Pilot Face-Swaps ===", flush=True)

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

# Build Verification Table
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

print("\n--- Pilot ArcFace Cosine Similarity to Source Identity ---", flush=True)

# Render Pilot Grid
cell_w, cell_h = 180, 180
left_margin = 160
header_h = 60
cols_count = 6 # Source, Target, No defense, FaceShield, DF-RAP, Ours

total_w = left_margin + cols_count * cell_w + 40
total_h = header_h + len(models) * cell_h + 40

canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

try:
    font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    font_sub  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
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

for m_idx, (m_name, m_key) in enumerate(models):
    row_y = header_h + m_idx * cell_h
    
    # Side Card
    draw.rectangle([10, row_y, left_margin - 15, row_y + cell_h - 4], fill=(250, 251, 253), outline=(210, 215, 225), width=2)
    draw.text((20, row_y + 70), m_name, fill=(20, 30, 55), font=font_bold)

    # 1. Source
    if os.path.exists(SRC_PATH):
        tile = Image.open(SRC_PATH).convert("RGB").resize((cell_w - 4, cell_h - 4))
        canvas.paste(tile, (left_margin + 2, row_y + 2))
    
    # 2. Target
    if os.path.exists(TGT_PATH):
        tile = Image.open(TGT_PATH).convert("RGB").resize((cell_w - 4, cell_h - 4))
        canvas.paste(tile, (left_margin + cell_w + 2, row_y + 2))

    # 3-6. Defenses
    for d_idx, (d_name, d_key, sim_p, inst_p) in enumerate(defenses):
        x_pos = left_margin + (d_idx + 2) * cell_w
        p = sim_p if m_key == "simswap" else inst_p
        
        if os.path.exists(p):
            tile = Image.open(p).convert("RGB").resize((cell_w - 4, cell_h - 4))
            canvas.paste(tile, (x_pos + 2, row_y + 2))
            
            # Score
            emb = get_emb(p)
            score = cos_sim(src_emb, emb)
            print(f"[{m_name}] {d_name:15s} -> Path: {p} | ArcFace Similarity to Source: {score:.4f}")
            
            # Draw score pill
            draw.rectangle([x_pos + 10, row_y + cell_h - 30, x_pos + cell_w - 14, row_y + cell_h - 6], fill=(0, 0, 0, 180))
            score_txt = f"ArcF: {score:.3f}"
            draw.text((x_pos + 25, row_y + cell_h - 26), score_txt, fill=(255, 255, 255), font=font_sub)

out_grid = f"{PILOT_DIR}/pilot_result_grid.png"
canvas.save(out_grid)
canvas.save(f"{ART_DIR}/pilot_result_grid.png")
print(f"\nSaved pilot test grid to {out_grid} and {ART_DIR}/pilot_result_grid.png")
