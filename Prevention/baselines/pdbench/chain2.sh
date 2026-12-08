#!/bin/bash
CS=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study
PD=/data2/deepfake/DeepFake_Prevention/Prevention/pdbench
# 산출물 200장이 찰 때까지 대기. 공격 프로세스가 사라지면 중단.
while [ "$(ls $CS/protected_celebahq_vae_t020/*.png 2>/dev/null | wc -l)" -lt 200 ]; do
  pgrep -f attack_2term_ens.py > /dev/null || { echo "[chain] 공격 프로세스 소멸 - 중단"; exit 1; }
  sleep 120
done
echo "[chain] ours 보호 완료 200장"
cd $PD
CUDA_VISIBLE_DEVICES=1 /home/deepfake/miniforge3/envs/simswap/bin/python run_ours_swap.py
CUDA_VISIBLE_DEVICES="" /data2/cache/pipeline/envs/instantid_faceswap/bin/python score_baselines.py > score_final.log 2>&1
echo "[chain] ALL_DONE"
