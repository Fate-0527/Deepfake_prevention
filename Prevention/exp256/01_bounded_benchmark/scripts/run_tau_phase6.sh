#!/bin/bash
# 4차: 스텝 축이 실제로 이득이었으므로 800 까지 연장해 포화점을 찾는다.
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
OUT=$E/tau/G5; mkdir -p $OUT
[ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] || {
  t0=$(date +%s); echo "[tau] G5 시작  tau_vae=0.71 tau_id=-0.12  steps=3200  $(date '+%H:%M:%S')"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python \
    $P/attack_eot_pilot.py --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 3200 --r50_only \
    --tau_vae 0.71 --tau_id -0.12 \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 >> $E/logs/tau_G5.log 2>&1
  echo "[tau] G5 = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"; }
echo "PHASE6_DONE $(date)"
