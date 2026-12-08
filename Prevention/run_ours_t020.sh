#!/bin/bash
# Ours VAE-only τ=0.20, 200장, GPU 2장 분할
CS=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study
cd $CS
for G in 0 1; do
  SHARD=$G NSHARD=2 \
  TAU_VAE=0.20 LAM_VAE=1.0 LAM_ARC=0 \
  SRC_DIR=$CS/sources_celebahq MASK_DIR=$CS/masks_celebahq \
  OUT_DIR=$CS/protected_celebahq_vae_t020 \
  CUDA_VISIBLE_DEVICES=$G \
  nohup /data2/cache/pipeline/envs/protect_image/bin/python attack_2term_ens.py \
    > $CS/ours_t020_g$G.log 2>&1 &
done
wait
