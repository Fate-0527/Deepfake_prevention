#!/bin/bash
# 무제약 CW τ 확장 — LPIPS 바닥과 CIDR 붕괴 경계를 찾는다
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
run () {
  local TAG=$1 TV=$2 TI=$3
  local OUT=$E/tau/$TAG; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[tau] $TAG 완료됨"; return; }
  local t0=$(date +%s); echo "[tau] $TAG 시작 $(date '+%H:%M:%S')  무제약 τ=$TV/$TI"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only \
    --tau_vae $TV --tau_id $TI --bsearch 5 --c_init 1000 \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 >> $E/logs/tau_$TAG.log 2>&1
  echo "[tau] $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
}
run UB_t95  0.95 -0.12      # tau_vae 더 느슨
run UB_i05  0.88 -0.05      # tau_id 도 느슨 (신원 축)
echo "UB_MORE_DONE $(date)"
