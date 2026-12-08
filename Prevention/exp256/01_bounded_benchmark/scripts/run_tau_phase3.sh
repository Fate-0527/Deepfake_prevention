#!/bin/bash
# 3차: tau 와 직교하는 두 축. 기준은 V3 설정(tau_vae 0.71, tau_id -0.12).
#   G1 = 스텝 400  — 제약이 만족되는 체제에서 탐색을 늘리면 delta 가 줄어드는가
#   G2 = --eot_vae — VAE 항에도 EOT. 고주파 알갱이를 직접 겨냥
set -u
E=/data2/deepfake/exp256
P=/data2/deepfake/DeepFake_Prevention/Prevention
run () {  # TAG STEPS EXTRA
  local TAG=$1 ST=$2; shift 2
  local OUT=$E/tau/$TAG
  mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[tau] $TAG 완료됨"; return; }
  local t0=$(date +%s)
  echo "[tau] $TAG 시작  tau_vae=0.71 tau_id=-0.12  steps=$ST $*  $(date '+%H:%M:%S')"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python \
    $P/attack_eot_pilot.py --eps 8.0 --eot_k 4 --eot_min 0.25 --steps $ST --r50_only \
    --tau_vae 0.71 --tau_id -0.12 "$@" \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/tau_$TAG.log 2>&1
  echo "[tau] $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
}
run G1 400
run G2 200 --eot_vae
echo "PHASE3_DONE $(date)"
