#!/bin/bash
# 이진탐색이 찾은 c≈25 를 연속 800스텝에 적용 — 지금까지 최고(c=50)보다 나은지 확인
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
OUT=$E/tau/C25_800; mkdir -p $OUT
[ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] || {
  t0=$(date +%s); echo "[tau] C25_800 시작 $(date '+%H:%M:%S')  c=25 steps=800"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python \
    $P/attack_eot_pilot.py --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
    --tau_vae 0.71 --tau_id -0.12 --c_vae 25 --c_id 25 \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 >> $E/logs/tau_C25_800.log 2>&1
  echo "[tau] C25_800 = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"; }
echo "C25_DONE $(date)"
