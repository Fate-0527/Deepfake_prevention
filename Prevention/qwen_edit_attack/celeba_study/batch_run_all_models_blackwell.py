# -*- coding: utf-8 -*-
"""Sequential runner to generate all missing VAE pilot swap outputs on Blackwell server.
"""
import os, sys, subprocess

PY_ENV = "/home/deepfake/Proactive_Defense/envs/protect_image/bin/python"
TARGET_IMG = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.jpg"
SRC_CLEAN  = "/tmp/vae_pilot_1to1/sources/clean"
SRC_NEW11  = "/tmp/vae_pilot_1to1/sources/ours_balanced_1to1"
SWAP_ROOT  = "/tmp/vae_pilot_1to1/swaps"

tasks = [
    # (runner, model, src_dir, out_dir)
    ("qwen", "Qwen/Qwen-Image-Edit-2509", SRC_CLEAN, f"{SWAP_ROOT}/qwen2509_clean"),
    ("qwen", "Qwen/Qwen-Image-Edit-2511", SRC_CLEAN, f"{SWAP_ROOT}/qwen2511_clean"),
    ("qwen", "Qwen/Qwen-Image-Edit-2511", SRC_NEW11, f"{SWAP_ROOT}/qwen2511_ours_new11"),
    ("klein", "4b", SRC_NEW11, f"{SWAP_ROOT}/klein4b_ours_new11"),
    ("klein", "9b", SRC_CLEAN, f"{SWAP_ROOT}/klein9b_clean"),
    ("klein", "9b", SRC_NEW11, f"{SWAP_ROOT}/klein9b_ours_new11"),
]

for runner, model, src, out in tasks:
    os.makedirs(out, exist_ok=True)
    print(f"\n>>> Running [{runner}] {model} on {src} -> {out}", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["SRC_DIR"] = src
    env["OUT"] = out
    env["BODY"] = TARGET_IMG
    
    if runner == "qwen":
        env["QWEN_MODEL"] = model
        cmd = [PY_ENV, "/tmp/qwen_batch_lora.py"]
    else:
        env["KLEIN_SIZE"] = model
        cmd = [PY_ENV, "/tmp/klein_swap.py"]
        
    r = subprocess.run(cmd, env=env)
    print(f"Finished {out} with exit code {r.returncode}", flush=True)

print("=== ALL SEQUENTIAL VAE PILOT TASKS COMPLETED ===", flush=True)
