# -*- coding: utf-8 -*-
"""Generate exact 1:1 balanced swap outputs for pilot images (img00000001 & img00000003) across:
- Qwen 2509
- Qwen 2511
- Flux Klein 4B
- Flux Klein 9B
"""
import os, sys, subprocess

PY_ENV = "/home/deepfake/Proactive_Defense/envs/protect_image/bin/python"
TARGET_IMG = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.jpg"
SRC_NEW11  = "/tmp/vae_pilot_1to1/sources/ours_balanced_1to1"
SWAP_ROOT  = "/tmp/vae_pilot_1to1/swaps"

# 1. Ensure protected noise for img00000003 is generated
for sid in ["img00000001", "img00000003"]:
    op = f"{SRC_NEW11}/{sid}.png"
    if not os.path.exists(op):
        print(f"Generating 1:1 noise for {sid}...", flush=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["SRC"] = f"/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/{sid}.jpg"
        if not os.path.exists(env["SRC"]):
            env["SRC"] = f"/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/{sid}.png"
        env["KPS"] = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/source_kps_vae.npy"
        env["OUT"] = op
        env["LAM_VAE"] = "1.0"
        env["LAM_ID"] = "1.0"
        env["STEPS"] = "150"
        env["EPS"] = str(16.0 / 255.0)
        subprocess.run([PY_ENV, "/tmp/cw_vae_arcface.py"], env=env)

print("Protected sources (img1 & img3) ready!", flush=True)

models = [
    ("qwen", "Qwen/Qwen-Image-Edit-2509", f"{SWAP_ROOT}/qwen2509_ours_new11"),
    ("qwen", "Qwen/Qwen-Image-Edit-2511", f"{SWAP_ROOT}/qwen2511_ours_new11"),
    ("klein", "4b", f"{SWAP_ROOT}/klein4b_ours_new11"),
    ("klein", "9b", f"{SWAP_ROOT}/klein9b_ours_new11"),
]

for runner, model, out_dir in models:
    os.makedirs(out_dir, exist_ok=True)
    print(f"Running [{runner}] {model} -> {out_dir}...", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["SRC_DIR"] = SRC_NEW11
    env["OUT"] = out_dir
    env["BODY"] = TARGET_IMG

    if runner == "qwen":
        env["QWEN_MODEL"] = model
        cmd = [PY_ENV, "/tmp/qwen_batch_lora.py"]
    else:
        env["KLEIN_SIZE"] = model
        cmd = [PY_ENV, "/tmp/klein_swap.py"]

    subprocess.run(cmd, env=env)

print("=== ALL PILOT 1:1 SWAPS READY ===", flush=True)
