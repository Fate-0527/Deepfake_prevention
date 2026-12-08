#!/bin/bash
# 무제약 CW 에서 tau 를 느슨하게 올리며 Linf 가 어디까지 내려오는지 본다.
# 목표: Linf 가 bounded 의 8 과 같아지는 tau 를 찾고, 그 지점의 CIDR 을 비교한다.
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
# 앞선 무제약 작업이 끝날 때까지 대기 (GPU 중복 방지)
while pgrep -f attack_cw_unbounded >/dev/null; do sleep 120; done
run () {
  local TAG=$1 TV=$2
  local OUT=$E/tau/$TAG; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[tau] $TAG 완료됨"; return; }
  local t0=$(date +%s)
  echo "[tau] $TAG 시작 $(date '+%H:%M:%S')  무제약 tau_vae=$TV tau_id=-0.12"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only \
    --tau_vae $TV --tau_id -0.12 --bsearch 5 --c_init 1000 \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/tau_$TAG.log 2>&1
  echo "[tau] $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
}
run UB_t80 0.80
run UB_t88 0.88
echo "UB_TAUSWEEP_DONE $(date)"
