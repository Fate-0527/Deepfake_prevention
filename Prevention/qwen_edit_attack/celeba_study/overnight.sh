#!/bin/bash
# Unattended overnight run for the FFHQ study (ArcFace inverse-warp mask, plain CW).
# Phase A: attacks -> protected/   Phase B: swaps -> swaps/   Phase C: metrics -> results/
# Fully resumable: every phase skips work whose output already exists.
# Usage: ./celeba_study/overnight.sh <GPU> <SHARD> <NSHARDS> <LIMIT>
set -u
GPU=${1:-0}; SHARD=${2:-0}; NSHARDS=${3:-2}; LIMIT=${4:-60}
CD=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack
PY=/data2/cache/pipeline/envs/protect_image/bin/python
cd "$CD" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
METHOD=plain
LOG=celeba_study/results/overnight_gpu${GPU}.log
mkdir -p celeba_study/results

echo "=== GPU$GPU shard $SHARD/$NSHARDS limit=$LIMIT  $(date) ===" | tee -a "$LOG"

# wait until this GPU is free (the pilot may still be finishing)
while true; do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
  [ "$USED" -lt 2000 ] && break
  echo "  GPU$GPU busy (${USED}MiB), waiting..." | tee -a "$LOG"; sleep 120
done
echo "GPU$GPU free, starting $(date)" | tee -a "$LOG"

# ---------- Phase A: attacks ----------
n=0
for f in celeba_study/masks_ffhq/*.npz; do
  sid=$(basename "$f" .npz)
  [ $(( 10#$sid % NSHARDS )) -ne "$SHARD" ] && continue
  [ -f "celeba_study/protected/${sid}_${METHOD}.png" ] && continue
  [ "$n" -ge "$LIMIT" ] && break
  n=$((n+1))
  echo "[A $n/$LIMIT] attack $sid  $(date +%H:%M)" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=$GPU SRC=$sid METHOD=$METHOD MASK=arcface \
    TAU=0.25 STEPS=120 BSEARCH=2 C_INIT=3e4 \
    $PY celeba_study/attack_unified.py 2>&1 | grep -E "round|NO SUCCESS|^\{" | tee -a "$LOG"
done
echo "PHASE A DONE (attacked $n)  $(date)" | tee -a "$LOG"

# ---------- Phase B: swaps ----------
echo "[B] swaps starting $(date)" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES=$GPU SHARD=$SHARD NSHARDS=$NSHARDS METHOD=$METHOD \
  $PY celeba_study/swap_batch.py 2>&1 | grep -E "shard|saved|FAILED|DONE" | tee -a "$LOG"

# ---------- Phase C: metrics ----------
echo "[C] metrics $(date)" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES=$GPU METHOD=$METHOD $PY celeba_study/eval_all.py 2>&1 | tail -8 | tee -a "$LOG"
echo "=== GPU$GPU ALL DONE $(date) ===" | tee -a "$LOG"
