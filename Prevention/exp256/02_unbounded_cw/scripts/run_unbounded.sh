#!/bin/bash
# 무제약(original) CW — 지금 조건(CelebA 256, 동일 모델)에서 bounded 와 직접 비교.
#  UB_same : bounded 와 같은 목표(tau 0.71/-0.12). 같은 제약 수준에서 L∞·화질 비교
#  UB_tau10: 과거 무제약 시절 목표(tau_vae 0.10). 그때 설정을 지금 조건에서 재현
# 둘 다 c 이진탐색 5라운드 x 200스텝 (원조 C&W 방식, 상향 탐색 허용)
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
run () {
  local TAG=$1 TV=$2 TI=$3
  local OUT=$E/tau/$TAG; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[tau] $TAG 완료됨"; return; }
  local t0=$(date +%s)
  echo "[tau] $TAG 시작 $(date '+%H:%M:%S')  무제약 tau_vae=$TV tau_id=$TI"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only \
    --tau_vae $TV --tau_id $TI --bsearch 5 --c_init 1000 \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/tau_$TAG.log 2>&1
  echo "[tau] $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
}
run UB_same  0.71 -0.12
run UB_tau10 0.10 -0.50
echo "UNBOUNDED_DONE $(date)"
