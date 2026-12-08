#!/bin/bash
# PGD vs CW head-to-head on 10 non-minor FFHQ ids spanning the CW ISM range.
# CW protected/swap/metrics already exist (attack_unified.py METHOD=plain, already run).
# This script only runs the PGD side: attack -> swap -> (LPIPS/ISM computed separately after).
set -u
GPU=${1:-1}
CD=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack
PY=/data2/cache/pipeline/envs/protect_image/bin/python
cd "$CD" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IDS=(00087 00243 00028 00159 00017 00182 00257 00158 00069 00196)
LOG=celeba_study/results/pgd_compare.log
mkdir -p celeba_study/results celeba_study/swaps_pgd

echo "=== PGD attack phase  $(date) ===" | tee -a "$LOG"
for sid in "${IDS[@]}"; do
  if [ -f "celeba_study/protected_pgd/${sid}_pgd.png" ]; then
    echo "skip attack $sid (exists)" | tee -a "$LOG"; continue
  fi
  echo "[attack] $sid  $(date +%H:%M)" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=$GPU SRC=$sid MASK=arcface EPS_255=16 \
    $PY celeba_study/attack_pgd.py 2>&1 | grep -E "^\{|saved" | tee -a "$LOG"
done
echo "=== PGD attack phase DONE  $(date) ===" | tee -a "$LOG"

echo "=== PGD swap phase  $(date) ===" | tee -a "$LOG"
PROMPT="Replace the entire person in image 1 with the woman in image 2 — her face, hair, and black dress. Keep image 1's background, lighting, and camera framing. One coherent photorealistic person."
CUDA_VISIBLE_DEVICES=$GPU $PY - "$PROMPT" <<'PYEOF' 2>&1 | grep -E "loaded|saved|skip|DONE" | tee -a celeba_study/results/pgd_compare.log
import os, sys, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
PROMPT=sys.argv[1] if len(sys.argv)>1 else ""
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=ROOT+"celeba_study/"
IDS=["00087","00243","00028","00159","00017","00182","00257","00158","00069","00196"]
pipe=QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs",1.0)
body=Image.open(ROOT+"data/target.jpg").convert("RGB")
print("loaded", flush=True)
for sid in IDS:
    out=os.path.join(HERE,"swaps_pgd",f"{sid}_pgd.png")
    if os.path.exists(out): print(f"skip {sid}", flush=True); continue
    head=Image.open(os.path.join(HERE,"protected_pgd",f"{sid}_pgd.png")).convert("RGB")
    img=pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
             generator=torch.manual_seed(0), true_cfg_scale=4.0,
             num_inference_steps=20, num_images_per_prompt=1).images[0]
    img.save(out); print(f"saved {sid}", flush=True)
print("SWAP DONE", flush=True)
PYEOF
echo "=== ALL DONE  $(date) ===" | tee -a "$LOG"
