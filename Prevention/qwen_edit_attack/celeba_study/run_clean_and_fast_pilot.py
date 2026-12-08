# -*- coding: utf-8 -*-
"""Streamlined VAE Pilot Test Runner (Blackwell Server).
Sequentially generates:
1. 1:1 Balanced Protected Sources for test samples img00000001 & img00000003
2. Clean (No Defense) and New 1:1 Balanced Swap Outputs for:
   - Qwen 2509
   - Qwen 2511
   - Flux Klein 4B
   - Flux Klein 9B

Avoids OOM by running models sequentially and releasing GPU memory after each model.
"""
import sys, os, time, glob, subprocess, torch
from PIL import Image, ImageDraw, ImageFont

PY_ENV = "/home/deepfake/Proactive_Defense/envs/protect_image/bin/python"
BASE_DIR = "/home/deepfake/Proactive_Defense/qwen_edit_attack"
CS_DIR = f"{BASE_DIR}/data/sources_celebahq"
PILOT_DIR = "/tmp/vae_pilot_1to1"
os.makedirs(f"{PILOT_DIR}/sources/clean", exist_ok=True)
os.makedirs(f"{PILOT_DIR}/sources/ours_balanced_1to1", exist_ok=True)
os.makedirs(f"{PILOT_DIR}/swaps", exist_ok=True)
os.makedirs(f"{PILOT_DIR}/results", exist_ok=True)

TARGET_IMG = f"{BASE_DIR}/data/target.jpg"
KPS_FILE = f"{BASE_DIR}/data/source_kps_vae.npy"

sample_sids = ["img00000001", "img00000003"]

print("=== Starting Streamlined Blackwell VAE Pilot Test ===", flush=True)

# 1. Prepare Clean Sources & Optimize 1:1 Protected Sources
for sid in sample_sids:
    sp = f"{CS_DIR}/{sid}.png"
    if not os.path.exists(sp): sp = f"{CS_DIR}/{sid}.jpg"
    cp = f"{PILOT_DIR}/sources/clean/{sid}.png"
    if os.path.exists(sp):
        Image.open(sp).convert("RGB").save(cp)

    op = f"{PILOT_DIR}/sources/ours_balanced_1to1/{sid}.png"
    if not os.path.exists(op):
        print(f"Optimizing 1:1 noise for {sid}...", flush=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["SRC"] = cp
        env["KPS"] = KPS_FILE
        env["OUT"] = op
        env["LAM_VAE"] = "1.0"
        env["LAM_ID"] = "1.0"
        env["STEPS"] = "150"
        env["EPS"] = str(16.0 / 255.0)
        
        cmd = [PY_ENV, "/tmp/cw_vae_arcface.py"]
        subprocess.run(cmd, cwd=BASE_DIR, env=env)

print("1:1 Protected Sources Ready!", flush=True)

# 2. Run Model Generations Sequentially
vae_models = [
    ("Qwen 2509", "Qwen/Qwen-Image-Edit-2509", "qwen2509", "qwen"),
    ("Qwen 2511", "Qwen/Qwen-Image-Edit-2511", "qwen2511", "qwen"),
    ("Flux Klein 4B", "4b", "klein4b", "klein"),
    ("Flux Klein 9B", "9b", "klein9b", "klein")
]

for m_label, m_model, m_key, m_type in vae_models:
    print(f"\n--- Generating Swaps for [{m_label}] ---", flush=True)
    out_clean = f"{PILOT_DIR}/swaps/{m_key}_clean"
    out_new11 = f"{PILOT_DIR}/swaps/{m_key}_ours_new11"
    os.makedirs(out_clean, exist_ok=True)
    os.makedirs(out_new11, exist_ok=True)

    # Clean Inputs
    env_c = os.environ.copy()
    env_c["CUDA_VISIBLE_DEVICES"] = "0"
    env_c["SRC_DIR"] = f"{PILOT_DIR}/sources/clean"
    env_c["OUT"] = out_clean
    env_c["BODY"] = TARGET_IMG

    # New 1:1 Inputs
    env_n = os.environ.copy()
    env_n["CUDA_VISIBLE_DEVICES"] = "0"
    env_n["SRC_DIR"] = f"{PILOT_DIR}/sources/ours_balanced_1to1"
    env_n["OUT"] = out_new11
    env_n["BODY"] = TARGET_IMG

    if m_type == "qwen":
        env_c["QWEN_MODEL"] = m_model
        env_n["QWEN_MODEL"] = m_model
        cmd_script = "/tmp/qwen_batch_lora.py"
    else:
        env_c["KLEIN_SIZE"] = m_model
        env_n["KLEIN_SIZE"] = m_model
        cmd_script = "/tmp/klein_swap.py"

    subprocess.run([PY_ENV, cmd_script], env=env_c)
    subprocess.run([PY_ENV, cmd_script], env=env_n)

print("\n=== ALL VAE PILOT SWAPS GENERATED SUCCESSFULLY ===", flush=True)
