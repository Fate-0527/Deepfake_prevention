#!/bin/bash
CS=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study
# ours 공격 프로세스가 모두 끝날 때까지 대기
while pgrep -f "attack_2term_ens.py" > /dev/null; do sleep 60; done
echo "[chain] ours 보호 완료: $(ls $CS/protected_celebahq_vae_t020/*.png 2>/dev/null | wc -l)장"
cd /data2/deepfake/DeepFake_Prevention/Prevention/pdbench
CUDA_VISIBLE_DEVICES=1 /home/deepfake/miniforge3/envs/simswap/bin/python run_ours_swap.py
CUDA_VISIBLE_DEVICES="" /data2/cache/pipeline/envs/instantid_faceswap/bin/python score_baselines.py > score_final.log 2>&1
echo "[chain] ALL_DONE"
