# -*- coding: utf-8 -*-
"""Generate Local 1:1 Balanced Defended Swap Outputs for Pilot Test (img00000001 & img00000003).
Runs on local GPU 0 (49GB VRAM) with fast 50 steps optimization.
"""
import sys, os, time, glob, subprocess, torch
from PIL import Image

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
PILOT_DIR = "/tmp/pilot_test_1to1"
os.makedirs(f"{PILOT_DIR}/sources/clean", exist_ok=True)
os.makedirs(f"{PILOT_DIR}/sources/ours_balanced_1to1", exist_ok=True)
os.makedirs(f"{PILOT_DIR}/swaps", exist_ok=True)

TARGET_IMG = "/data2/deepfake/target_candidates/m1.5.png"
KPS_FILE = f"{BASE_DIR}/qwen_edit_attack/data/source_kps_vae.npy"

sample_sids = ["img00000001", "img00000003"]
PY_ENV = "/data2/cache/pipeline/envs/protect_image/bin/python"

print("=== STAGE 1: Generating 1:1 Balanced Protected Noise Sources ===", flush=True)

for sid in sample_sids:
    sp = f"{CS_DIR}/sources_celebahq/{sid}.png"
    if not os.path.exists(sp): sp = f"{CS_DIR}/sources_celebahq/{sid}.jpg"
    cp = f"{PILOT_DIR}/sources/clean/{sid}.png"
    if os.path.exists(sp):
        Image.open(sp).convert("RGB").save(cp)

    op = f"{PILOT_DIR}/sources/ours_balanced_1to1/{sid}.png"
    if not os.path.exists(op):
        print(f"Optimizing 1:1 noise for {sid} -> {op}...", flush=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["SRC"] = cp
        env["KPS"] = KPS_FILE
        env["OUT"] = op
        env["LAM_VAE"] = "1.0"
        env["LAM_ID"] = "1.0"
        env["STEPS"] = "50"
        env["EPS"] = str(16.0 / 255.0)
        
        cmd = [PY_ENV, f"{BASE_DIR}/qwen_edit_attack/attack/cw_vae_arcface.py"]
        subprocess.run(cmd, cwd=f"{BASE_DIR}/qwen_edit_attack", env=env)

print("Protected 1:1 Sources Generated Successfully!", flush=True)

# STAGE 2: Model Generations
models = [
    ("Qwen 2509", "Qwen/Qwen-Image-Edit-2509", "qwen2509", "qwen"),
    ("Qwen 2511", "Qwen/Qwen-Image-Edit-2511", "qwen2511", "qwen"),
    ("Flux Klein 4B", "4b", "klein4b", "klein"),
    ("Flux Klein 9B", "9b", "klein9b", "klein")
]

for m_label, m_model, m_key, m_type in models:
    out_dir = f"{PILOT_DIR}/swaps/{m_key}_ours_new11"
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n--- Running [{m_label}] Swap Generation -> {out_dir} ---", flush=True)
    
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["SRC_DIR"] = f"{PILOT_DIR}/sources/ours_balanced_1to1"
    env["OUT"] = out_dir
    env["BODY"] = TARGET_IMG

    if m_type == "qwen":
        env["QWEN_MODEL"] = m_model
        cmd_script = f"{BASE_DIR}/qwen_edit_attack/celeba_study/run_qwen_swap_single.py"
    else:
        env["KLEIN_SIZE"] = m_model
        cmd_script = f"{BASE_DIR}/qwen_edit_attack/celeba_study/run_klein_swap_single.py"

    subprocess.run([PY_ENV, cmd_script], env=env)

print("\n=== LOCAL 1:1 BALANCED SWAPS GENERATED SUCCESSFULLY ===", flush=True)
