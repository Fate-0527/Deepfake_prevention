#!/bin/bash
# 야간 작업 2건 (로컬 GPU1, Blackwell 과 무관)
#  ① C50_800 : c=50 + 800스텝  — c=200 보다 나은지 확인
#  ② BS      : c 이진탐색 4라운드 x 200스텝 — 연산량은 800스텝과 동일
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
run () {  # TAG SCRIPT 추가인자...
  local TAG=$1 SC=$2; shift 2
  local OUT=$E/tau/$TAG; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[tau] $TAG 완료됨"; return; }
  local t0=$(date +%s)
  echo "[tau] $TAG 시작 $(date '+%H:%M:%S')  $*"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/$SC \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --r50_only --tau_vae 0.71 --tau_id -0.12 "$@" \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/tau_$TAG.log 2>&1
  echo "[tau] $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
}
run C50_800 attack_eot_pilot.py  --steps 800 --c_vae 50 --c_id 50
run BS      attack_cw_bsearch.py --steps 200 --bsearch 4 --c_init 200
echo "OVERNIGHT_DONE $(date)"
