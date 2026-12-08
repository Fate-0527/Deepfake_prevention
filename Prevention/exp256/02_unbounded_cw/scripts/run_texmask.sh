#!/bin/bash
# 질감 마스킹 — 평탄한 영역의 섭동에 더 큰 벌점. 같은 방어에서 "보이는 방식"만 바꾼다.
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
while pgrep -f "attack_eot_pilot.py|attack_cw_" >/dev/null; do sleep 120; done
run () {
  local TAG=$1 TM=$2
  local OUT=$E/tau/$TAG; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[tau] $TAG 완료됨"; return; }
  local t0=$(date +%s); echo "[tau] $TAG 시작 $(date '+%H:%M:%S')  무제약 τ=0.80 tex_mask=$TM"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only \
    --tau_vae 0.80 --tau_id -0.12 --bsearch 5 --c_init 1000 --tex_mask $TM \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 >> $E/logs/tau_$TAG.log 2>&1
  echo "[tau] $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
}
run TM02 0.02     # 공격적
run TM05 0.05     # 완만
echo "TEXMASK_DONE $(date)"
