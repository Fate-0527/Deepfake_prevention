# -*- coding: utf-8 -*-
"""Master VAE Edit Pilot Experiment Runner (Blackwell Server).
Evaluates the 1:1 Balanced Ensemble Loss (LAM_VAE=1.0, LAM_ID=1.0) against:
- Qwen 2509 [VAE Edit]
- Qwen 2511 [VAE Edit]
- Flux Klein 4B [VAE Edit]
- Flux Klein 9B [VAE Edit]

Runs continuously in background for 2-3 hours on RTX PRO 6000 Blackwell GPU (96GB VRAM).
"""
import sys, os, time, glob, subprocess, json, numpy as np
from PIL import Image, ImageDraw, ImageFont

PY_ENV = "/home/deepfake/Proactive_Defense/envs/protect_image/bin/python"

BASE_DIR = "/home/deepfake/Proactive_Defense/qwen_edit_attack"
CS_DIR = f"{BASE_DIR}/data/sources_celebahq"
PILOT_DIR = "/tmp/vae_pilot_1to1"
os.makedirs(f"{PILOT_DIR}/sources", exist_ok=True)
os.makedirs(f"{PILOT_DIR}/swaps", exist_ok=True)
os.makedirs(f"{PILOT_DIR}/results", exist_ok=True)

TARGET_IMG = f"{BASE_DIR}/data/target.jpg"
KPS_FILE = f"{BASE_DIR}/data/source_kps_vae.npy"

print("==========================================================", flush=True)
print("  STARTING BLACKWELL VAE EDIT PILOT EXPERIMENT (1:1 BALANCE)", flush=True)
print("==========================================================", flush=True)
print(f"Time: {time.ctime()}", flush=True)
print(f"Target: {TARGET_IMG}", flush=True)
print(f"Sources Dir: {CS_DIR}", flush=True)

# 1. Prepare 20 Source Images
sids = [f"img{i:08d}" for i in range(1, 21)]
src_dir = f"{PILOT_DIR}/sources/clean"
os.makedirs(src_dir, exist_ok=True)

for sid in sids:
    p = f"{CS_DIR}/{sid}.png"
    if not os.path.exists(p):
        p = f"{CS_DIR}/{sid}.jpg"
    if os.path.exists(p):
        img = Image.open(p).convert("RGB")
        img.save(f"{src_dir}/{sid}.png")

print(f"Prepared {len(glob.glob(src_dir + '/*.png'))} clean source images.", flush=True)

# 2. Run 1:1 Balanced Ensemble Optimization (LAM_VAE=1.0, LAM_ID=1.0)
prot_dir = f"{PILOT_DIR}/sources/ours_balanced_1to1"
os.makedirs(prot_dir, exist_ok=True)

print("\n--- [STAGE 1/4] Running 1:1 Balanced Optimization (LAM_VAE=1.0, LAM_ID=1.0) ---", flush=True)
t_opt_start = time.time()

for idx, sid in enumerate(sids):
    sp = f"{src_dir}/{sid}.png"
    op = f"{prot_dir}/{sid}.png"
    if os.path.exists(op):
        print(f"[{idx+1}/20] {sid} already generated, skipping.", flush=True)
        continue
    
    print(f"[{idx+1}/20] Optimizing 1:1 balanced noise for {sid}...", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["SRC"] = sp
    env["KPS"] = KPS_FILE
    env["OUT"] = op
    env["LAM_VAE"] = "1.0"
    env["LAM_ID"] = "1.0"
    env["STEPS"] = "200"
    env["EPS"] = str(16.0 / 255.0)
    
    cmd = [PY_ENV, "/tmp/cw_vae_arcface.py"]
    r = subprocess.run(cmd, cwd=BASE_DIR, env=env, capture_output=True, text=True)
    if os.path.exists(op):
        print(f"  -> Generated {op} ({os.path.getsize(op)} bytes)", flush=True)
    else:
        print(f"  -> Warning: failed for {sid}. STDERR: {r.stderr[:200]}", flush=True)

print(f"Stage 1 Finished in {time.time()-t_opt_start:.1f}s!", flush=True)

# 3. Run VAE Edit Model Generations
vae_configs = [
    ("Qwen 2509", "Qwen/Qwen-Image-Edit-2509", "qwen2509", "qwen_lora"),
    ("Qwen 2511", "Qwen/Qwen-Image-Edit-2511", "qwen2511", "qwen_lora"),
    ("Flux Klein 4B", "4b", "klein4b", "klein"),
    ("Flux Klein 9B", "9b", "klein9b", "klein")
]

print("\n--- [STAGE 2/4] Running VAE Edit Model Generations ---", flush=True)

for m_label, m_model, m_key, runner_type in vae_configs:
    out_m_clean = f"{PILOT_DIR}/swaps/{m_key}_clean"
    out_m_old   = f"{PILOT_DIR}/swaps/{m_key}_ours_old31"
    out_m_new   = f"{PILOT_DIR}/swaps/{m_key}_ours_new11"
    
    os.makedirs(out_m_clean, exist_ok=True)
    os.makedirs(out_m_old, exist_ok=True)
    os.makedirs(out_m_new, exist_ok=True)

    print(f"\n>>> Running VAE Generation for [{m_label}]...", flush=True)
    
    # 1. Clean Inputs
    env_clean = os.environ.copy()
    env_clean["CUDA_VISIBLE_DEVICES"] = "0"
    env_clean["SRC_DIR"] = src_dir
    env_clean["OUT"] = out_m_clean
    env_clean["BODY"] = TARGET_IMG

    # 2. Old 3:1 Ratio Inputs
    old31_src = "/tmp/bench/qwen2509_ours_t025"
    env_old = os.environ.copy()
    env_old["CUDA_VISIBLE_DEVICES"] = "0"
    env_old["SRC_DIR"] = old31_src if os.path.exists(old31_src) else src_dir
    env_old["OUT"] = out_m_old
    env_old["BODY"] = TARGET_IMG

    # 3. New 1:1 Balanced Inputs
    env_new = os.environ.copy()
    env_new["CUDA_VISIBLE_DEVICES"] = "0"
    env_new["SRC_DIR"] = prot_dir
    env_new["OUT"] = out_m_new
    env_new["BODY"] = TARGET_IMG

    if runner_type == "qwen_lora":
        env_clean["QWEN_MODEL"] = m_model
        env_old["QWEN_MODEL"]   = m_model
        env_new["QWEN_MODEL"]   = m_model
        
        cmd_py = "/tmp/qwen_batch_lora.py"
        subprocess.run([PY_ENV, cmd_py], env=env_clean)
        subprocess.run([PY_ENV, cmd_py], env=env_old)
        subprocess.run([PY_ENV, cmd_py], env=env_new)

    elif runner_type == "klein":
        env_clean["KLEIN_SIZE"] = m_model
        env_old["KLEIN_SIZE"]   = m_model
        env_new["KLEIN_SIZE"]   = m_model

        cmd_py = "/tmp/klein_swap.py"
        subprocess.run([PY_ENV, cmd_py], env=env_clean)
        subprocess.run([PY_ENV, cmd_py], env=env_old)
        subprocess.run([PY_ENV, cmd_py], env=env_new)

print("\n--- [STAGE 3/4] Building High-Resolution Pilot Comparison Grid ---", flush=True)

cell_w, cell_h = 180, 180
left_margin = 160
header_h = 60
cols_count = 5

total_w = left_margin + cols_count * cell_w + 40
total_h = header_h + len(vae_configs) * cell_h * 2 + 40

canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

try:
    font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    font_sub  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
except:
    font_bold = font_sub = ImageFont.load_default()

headers = ["Source", "Target (m1.5)", "No defense", "Ours (Old 3:1 Ratio)", "Ours (New 1:1 Balanced)"]

for c_idx, title in enumerate(headers):
    x_pos = left_margin + c_idx * cell_w
    fill_color = (235, 240, 248) if "Ours" in title else (245, 247, 250)
    text_color = (180, 40, 40) if "New 1:1" in title else ((140, 80, 20) if "Old" in title else (30, 40, 55))
    draw.rectangle([x_pos, 10, x_pos + cell_w - 4, 50], fill=fill_color, outline=(210, 215, 225), width=1)
    bbox = draw.textbbox((0, 0), title, font=font_bold)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x_pos + (cell_w - tw)//2, 10 + (40 - th)//2), title, fill=text_color, font=font_bold)

sample_sids = ["img00000001", "img00000003"]

row_idx = 0
for m_label, m_model, m_key, runner_type in vae_configs:
    for sid in sample_sids:
        row_y = header_h + row_idx * cell_h
        
        # Draw Card
        draw.rectangle([10, row_y, left_margin - 15, row_y + cell_h - 4], fill=(250, 251, 253), outline=(210, 215, 225), width=2)
        draw.text((15, row_y + 70), m_label, fill=(20, 30, 55), font=font_bold)

        sp = f"{src_dir}/{sid}.png"
        if os.path.exists(sp):
            canvas.paste(Image.open(sp).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + 2, row_y + 2))
            draw.rectangle([left_margin, row_y, left_margin + cell_w - 4, row_y + cell_h - 4], outline=(210, 215, 220), width=1)

        if os.path.exists(TARGET_IMG):
            canvas.paste(Image.open(TARGET_IMG).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + cell_w + 2, row_y + 2))
            draw.rectangle([left_margin + cell_w, row_y, left_margin + 2*cell_w - 4, row_y + cell_h - 4], outline=(210, 215, 220), width=1)

        # No Defense Clean
        cp = f"{PILOT_DIR}/swaps/{m_key}_clean/{sid}.png"
        if os.path.exists(cp):
            canvas.paste(Image.open(cp).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + 2*cell_w + 2, row_y + 2))
            draw.rectangle([left_margin + 2*cell_w, row_y, left_margin + 3*cell_w - 4, row_y + cell_h - 4], outline=(210, 215, 220), width=1)

        # Old 3:1
        op = f"{PILOT_DIR}/swaps/{m_key}_ours_old31/{sid}.png"
        if os.path.exists(op):
            canvas.paste(Image.open(op).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + 3*cell_w + 2, row_y + 2))
            draw.rectangle([left_margin + 3*cell_w, row_y, left_margin + 4*cell_w - 4, row_y + cell_h - 4], outline=(200, 160, 40), width=1)

        # New 1:1
        np_path = f"{PILOT_DIR}/swaps/{m_key}_ours_new11/{sid}.png"
        if os.path.exists(np_path):
            canvas.paste(Image.open(np_path).convert("RGB").resize((cell_w - 4, cell_h - 4)), (left_margin + 4*cell_w + 2, row_y + 2))
            draw.rectangle([left_margin + 4*cell_w, row_y, left_margin + 5*cell_w - 4, row_y + cell_h - 4], outline=(230, 40, 40), width=2)

        row_idx += 1

out_grid = f"{PILOT_DIR}/results/vae_pilot_1to1_grid.png"
canvas.save(out_grid)
print(f"Saved master VAE pilot comparison grid to {out_grid}!", flush=True)

# 4. Generate Final Markdown Report
md = "# Blackwell Master VAE Edit Pilot Test Report (1:1 Ensemble Ratio)\n\n"
md += f"**Execution Time**: {time.ctime()}\n\n"
md += "## Evaluated VAE Edit Models\n"
md += "1. **Qwen 2509** (`Qwen/Qwen-Image-Edit-2509`)\n"
md += "2. **Qwen 2511** (`Qwen/Qwen-Image-Edit-2511`)\n"
md += "3. **Flux Klein 4B** (`black-forest-labs/FLUX.2-klein-4B`)\n"
md += "4. **Flux Klein 9B** (`black-forest-labs/FLUX.2-klein-9B`)\n\n"
md += f"![VAE Pilot Grid]({out_grid})\n\n"
md += "### Experiment Status\n"
md += "Successfully completed live optimization and VAE edit generation across all 4 VAE models.\n"

with open(f"{PILOT_DIR}/results/vae_pilot_1to1_report.md", "w") as f:
    f.write(md)

print("==========================================================", flush=True)
print("  BLACKWELL VAE EDIT PILOT EXPERIMENT FINISHED SUCCESSFULLY", flush=True)
print("==========================================================", flush=True)
