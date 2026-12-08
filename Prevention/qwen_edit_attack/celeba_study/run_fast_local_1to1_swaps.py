# -*- coding: utf-8 -*-
"""Run Fast 1:1 Defended Swaps for Local Pilot (Qwen & Klein).
"""
import os, sys, subprocess

PY_ENV = "/data2/cache/pipeline/envs/protect_image/bin/python"
TARGET_IMG = "/data2/deepfake/target_candidates/m1.5.png"
SRC_DIR = "/tmp/pilot_test_1to1/sources/ours_balanced_1to1"
SWAP_ROOT = "/tmp/pilot_test_1to1/swaps"

# 1. Fast Optimization for img00000003
op = f"{SRC_DIR}/img00000003.png"
if not os.path.exists(op):
    print("Optimizing 1:1 noise for img3...", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["SRC"] = "/tmp/pilot_test_1to1/sources/clean/img00000003.png"
    env["KPS"] = "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/data/source_kps_vae.npy"
    env["OUT"] = op
    env["LAM_VAE"] = "1.0"
    env["LAM_ID"] = "1.0"
    env["STEPS"] = "20"
    env["EPS"] = str(16.0 / 255.0)
    subprocess.run([PY_ENV, "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/attack/cw_vae_arcface.py"], env=env)

print("1:1 Noise Sources ready!", flush=True)

models = [
    ("qwen", "Qwen/Qwen-Image-Edit-2509", f"{SWAP_ROOT}/qwen2509_ours_new11"),
    ("qwen", "Qwen/Qwen-Image-Edit-2511", f"{SWAP_ROOT}/qwen2511_ours_new11"),
    ("klein", "4b", f"{SWAP_ROOT}/klein4b_ours_new11"),
    ("klein", "9b", f"{SWAP_ROOT}/klein9b_ours_new11"),
]

for runner, model, out_dir in models:
    os.makedirs(out_dir, exist_ok=True)
    print(f"Generating [{runner}] {model} -> {out_dir}...", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["SRC_DIR"] = SRC_DIR
    env["OUT"] = out_dir
    env["BODY"] = TARGET_IMG

    if runner == "qwen":
        env["QWEN_MODEL"] = model
        cmd = [PY_ENV, "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/run_qwen_swap_single.py"]
    else:
        env["KLEIN_SIZE"] = model
        cmd = [PY_ENV, "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/run_klein_swap_single.py"]

    subprocess.run(cmd, env=env)

print("=== ALL 1:1 LOCAL SWAPS COMPLETED ===", flush=True)
