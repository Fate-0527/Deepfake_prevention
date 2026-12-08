#!/bin/bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack
R=$PWD; PY=/data2/cache/pipeline/envs/protect_image/bin/python
echo "[chain] $(date +%H:%M) PHASE 1: ArcFace attack all 200 (GPU0)"
CUDA_VISIBLE_DEVICES=0 STEPS=200 OUT_DIR=$R/celeba_study/protected_celebahq_arcface \
  $PY celeba_study/attack_arcface_batch.py
echo "[chain] $(date +%H:%M) ARCFACE ATTACK PHASE DONE ($(ls $R/celeba_study/protected_celebahq_arcface/*.png 2>/dev/null|wc -l) imgs)"
echo "[chain] $(date +%H:%M) PHASE 2: swap arcface-protected (2 GPUs, offload, resumable)"
for G in 0 1; do
  CUDA_VISIBLE_DEVICES=$G SHARD=$G NSHARDS=2 OFFLOAD=1 PROT_SUFFIX=_arcface \
    SRC_DIR=$R/celeba_study/sources_celebahq \
    PROT_DIR=$R/celeba_study/protected_celebahq_arcface \
    BODY=$R/data/target.jpg \
    OUT_CLEAN=$R/celeba_study/swaps_celebahq_clean \
    OUT_PROT=$R/celeba_study/swaps_celebahq_arcface \
    $PY celeba_study/swap_celebahq.py > /tmp/swap_arc_g$G.log 2>&1 &
done
wait
echo "[chain] $(date +%H:%M) SWAP ARCFACE PHASE DONE"
