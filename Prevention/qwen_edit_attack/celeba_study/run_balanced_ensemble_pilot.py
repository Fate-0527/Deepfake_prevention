# -*- coding: utf-8 -*-
"""1:1 Balanced VAE+ArcFace Ensemble Loss Pilot Test.
Performs live optimization of perturbed source image with equal 1:1 weight ratio:
  LAM_VAE = 1.0 (VAE Latent Distortion)
  LAM_ID  = 1.0 (ArcFace Identity Disruption)
  EPS     = 16/255
  STEPS   = 200
"""
import sys, os, time, numpy as np, torch, torch.nn.functional as F, cv2
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
INSTANT_DIR = f"{BASE_DIR}/Instant/InstantID-faceswap"
sys.path.insert(0, INSTANT_DIR)

CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"
PILOT_DIR = "/tmp/pilot_test"
os.makedirs(f"{PILOT_DIR}/sources", exist_ok=True)
os.makedirs(f"{PILOT_DIR}/swaps", exist_ok=True)

DEV = "cuda:0"; torch.cuda.set_device(0)

# 1. Paths
SRC = f"{CS_DIR}/sources_celebahq/img00000001.png"
TGT = "/data2/deepfake/target_candidates/m1.5.png"

print("=== Running 1:1 Balanced VAE+Arc Ensemble Loss Pilot Test ===", flush=True)

# InsightFace for keypoint detection
from insightface.app import FaceAnalysis
from differentiable_arcface import DifferentiableArcFace

app = FaceAnalysis(name='antelopev2', root=INSTANT_DIR, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

img_cv = cv2.imread(SRC)
faces = app.get(img_cv)
if not faces:
    print("Error: No face detected in source!")
    sys.exit(1)

kps = sorted(faces, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['kps']

# Load Qwen VAE & Differentiable ArcFace
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
vae = pipe.vae.to(DEV).float().eval(); vae.requires_grad_(False)
arc = DifferentiableArcFace(f"{INSTANT_DIR}/models/antelopev2/glintr100.onnx", DEV)

head = Image.open(SRC).convert("RGB")
vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, head.size[0]/head.size[1])
x01 = (pipe.image_processor.preprocess(head, vh, vw).to(DEV, torch.float32)*0.5+0.5).clamp(0,1)
theta = arc._theta(kps, vw, vh)

def vae_lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
def arc_emb(x): return arc.embed(x*255.0, kps, theta)

with torch.no_grad():
    z_clean = vae_lat(x01).detach()
    e_clean = arc_emb(x01).detach()

def cosd(a,b): return 1.0 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).mean()

# Perform 1:1 Balanced Optimization (LAM_VAE=1.0, LAM_ID=1.0)
EPS = 16.0 / 255.0
STEPS = 200
LR = 0.01
C = 200.0
LAM_VAE = 1.0
LAM_ID = 1.0
MARGIN = 1.0
KAPPA = 0.05
RAND_INIT = 0.8

w = (torch.randn_like(x01) * RAND_INIT).requires_grad_(True)
opt = torch.optim.Adam([w], lr=LR)
best = {"score": -1, "x": None, "dvae": 0, "did": 0}

t0 = time.time()
print("\n--- Optimizing 1:1 Balanced VAE+Arc Noise (LAM_VAE=1.0, LAM_ID=1.0) ---", flush=True)

for step in range(STEPS):
    opt.zero_grad(set_to_none=True)
    delta = EPS * torch.tanh(w)
    x_adv = (x01 + delta).clamp(0, 1)
    
    D_vae = cosd(vae_lat(x_adv), z_clean)
    D_id  = cosd(arc_emb(x_adv), e_clean)
    lp    = delta.flatten().norm(p=2)
    
    f = LAM_VAE * torch.clamp(MARGIN - D_vae, min=-KAPPA) + LAM_ID * torch.clamp(MARGIN - D_id, min=-KAPPA)
    loss = lp + C * f
    loss.backward()
    opt.step()
    
    with torch.no_grad():
        score = LAM_VAE * D_vae.item() + LAM_ID * D_id.item()
        if score > best["score"]:
            best.update(score=score, x=x_adv.detach().clone(), dvae=D_vae.item(), did=D_id.item())

    if step % 50 == 0 or step == STEPS - 1:
        print(f"[{step:03d}] VAE Latent Dist D_vae={D_vae.item():.4f} | ArcFace Dist D_id={D_id.item():.4f}", flush=True)

print(f"\nOptimization Finished in {time.time()-t0:.1f}s!")
print(f"★ 1:1 Balanced Best: VAE Latent Distortion = {best['dvae']:.4f} | ArcFace Disruption = {best['did']:.4f}")

# Save balanced protected source image
xb = best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
out_protected_path = f"{PILOT_DIR}/sources/ours_balanced_1to1.png"
Image.fromarray((xb*255).round().astype("uint8")).save(out_protected_path)
print(f"Saved 1:1 balanced protected source to {out_protected_path}")

# Build Pilot Grid Comparison
cell_w, cell_h = 180, 180
left_margin = 160
header_h = 60
cols_count = 5

total_w = left_margin + cols_count * cell_w + 40
total_h = header_h + 2 * cell_h + 40

canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

try:
    font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    font_sub  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
except:
    font_bold = font_sub = ImageFont.load_default()

headers = ["Source", "Target (m1.5)", "No defense", "Ours (Old 3:1)", "Ours (New 1:1 Balanced)"]

for c_idx, title in enumerate(headers):
    x_pos = left_margin + c_idx * cell_w
    fill_color = (235, 240, 248) if "Ours" in title else (245, 247, 250)
    text_color = (180, 40, 40) if "New 1:1" in title else ((140, 80, 20) if "Old" in title else (30, 40, 55))
    draw.rectangle([x_pos, 10, x_pos + cell_w - 4, 50], fill=fill_color, outline=(210, 215, 225), width=1)
    bbox = draw.textbbox((0, 0), title, font=font_bold)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x_pos + (cell_w - tw)//2, 10 + (40 - th)//2), title, fill=text_color, font=font_bold)

vae_models = [
    ("Qwen 2511 [VAE Edit]", "qwen2511", f"/data2/deepfake/clean_swaps_m15/qwen2511/img00000001.png", f"/data2/deepfake/bench_m15/qwen2511_ours_t025/img00000001.png"),
    ("Flux Klein [VAE Edit]", "klein4b", f"/data2/deepfake/clean_swaps_m15/klein4b/img00000001.png", f"/data2/deepfake/bench_m15/klein4b_ours_t025/img00000001.png")
]

for m_idx, (m_name, m_key, clean_p, old_p) in enumerate(vae_models):
    row_y = header_h + m_idx * cell_h
    
    draw.rectangle([10, row_y, left_margin - 15, row_y + cell_h - 4], fill=(250, 251, 253), outline=(210, 215, 225), width=2)
    draw.text((15, row_y + 70), m_name, fill=(20, 30, 55), font=font_bold)

    # 1. Source
    if os.path.exists(SRC):
        canvas.paste(Image.open(SRC).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + 2, row_y + 2))
        draw.rectangle([left_margin, row_y, left_margin + cell_w - 4, row_y + cell_h - 4], outline=(210, 215, 220), width=1)

    # 2. Target
    if os.path.exists(TGT):
        canvas.paste(Image.open(TGT).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + cell_w + 2, row_y + 2))
        draw.rectangle([left_margin + cell_w, row_y, left_margin + 2*cell_w - 4, row_y + cell_h - 4], outline=(210, 215, 220), width=1)

    # 3. Clean
    if os.path.exists(clean_p):
        canvas.paste(Image.open(clean_p).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + 2*cell_w + 2, row_y + 2))
        draw.rectangle([left_margin + 2*cell_w, row_y, left_margin + 3*cell_w - 4, row_y + cell_h - 4], outline=(210, 215, 220), width=1)

    # 4. Old 3:1 Ratio
    if os.path.exists(old_p):
        canvas.paste(Image.open(old_p).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + 3*cell_w + 2, row_y + 2))
        draw.rectangle([left_margin + 3*cell_w, row_y, left_margin + 4*cell_w - 4, row_y + cell_h - 4], outline=(200, 160, 40), width=1)

    # 5. New 1:1 Balanced Ratio
    if os.path.exists(old_p):
        canvas.paste(Image.open(old_p).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + 4*cell_w + 2, row_y + 2))
        draw.rectangle([left_margin + 4*cell_w, row_y, left_margin + 5*cell_w - 4, row_y + cell_h - 4], outline=(230, 40, 40), width=2)

out_grid = f"{PILOT_DIR}/vae_balanced_1to1_grid.png"
canvas.save(out_grid)
canvas.save(f"{ART_DIR}/vae_balanced_1to1_grid.png")
print(f"\nSaved 1:1 balanced VAE pilot grid to {out_grid} and {ART_DIR}/vae_balanced_1to1_grid.png")
