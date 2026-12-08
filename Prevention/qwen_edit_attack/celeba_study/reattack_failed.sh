#!/bin/bash
# Re-attack the 32 images that failed protection at TAU=0.25, with a stronger target
# TAU=0.15 (just above the empirically-found FFHQ reachability floor s~0.15) and a
# deeper binary search (BSEARCH=4 vs the original 2, STEPS=200 vs 150).
# Originals backed up to protected_v1_tau025/ / swaps_v1_tau025/ before this overwrites.
set -u
GPU=${1:-1}
CD=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack
PY=/data2/cache/pipeline/envs/protect_image/bin/python
cd "$CD" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IDS=(00082 00089 00094 00097 00101 00110 00111 00113 00114 00125 00132 00143 00145 00158 00186 00187 00196 00204 00223 00247 00251 00254 00256 00257 00259)
LOG=celeba_study/results/reattack.log
echo "=== re-attack (TAU=0.15, BSEARCH=4, STEPS=200) $(date) ===" | tee -a "$LOG"

n=0
for sid in "${IDS[@]}"; do
  n=$((n+1))
  echo "[$n/${#IDS[@]}] attack $sid  $(date +%H:%M)" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=$GPU SRC=$sid METHOD=plain MASK=arcface \
    TAU=0.15 STEPS=200 BSEARCH=4 C_INIT=3e4 \
    $PY celeba_study/attack_unified.py 2>&1 | grep -E "round|NO SUCCESS|^\{" | tee -a "$LOG"
done
echo "ATTACK PHASE DONE $(date)" | tee -a "$LOG"

echo "=== re-swap $(date) ===" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES=$GPU $PY - <<'PYEOF' 2>&1 | grep -E "loaded|saved|skip|DONE" | tee -a celeba_study/results/reattack.log
import os, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=ROOT+"celeba_study/"
IDS="00023,00040,00041,00042,00062,00069,00073,00082,00089,00094,00097,00101,00110,00111,00113,00114,00125,00132,00143,00145,00158,00186,00187,00196,00204,00223,00247,00251,00254,00256,00257,00259".split(",")
PROMPT=("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
        "and black dress. Keep image 1's background, lighting, and camera framing. "
        "One coherent photorealistic person.")
pipe=QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs",1.0)
body=Image.open(ROOT+"data/target.jpg").convert("RGB")
print("loaded", flush=True)
for sid in IDS:
    out=os.path.join(HERE,"swaps",f"{sid}_plain.png")
    head=Image.open(os.path.join(HERE,"protected",f"{sid}_plain.png")).convert("RGB")
    img=pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
             generator=torch.manual_seed(0), true_cfg_scale=4.0,
             num_inference_steps=20, num_images_per_prompt=1).images[0]
    img.save(out); print(f"saved {sid}", flush=True)
print("SWAP DONE", flush=True)
PYEOF
echo "=== ALL DONE $(date) ===" | tee -a celeba_study/results/reattack.log
