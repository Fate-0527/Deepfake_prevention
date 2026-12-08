#!/bin/bash
# 0단계 검증: kappa 제거가 tau 재표기와 동치인지 확인.
#   기존 UB_t95 : tau_vae 0.95, kappa 0.05  -> 실효 목표 0.90
#   신규 K0_t90 : tau_vae 0.90, kappa 0     -> 실효 목표 0.90
# 기울기가 동일하므로 같은 해가 나와야 한다. 달성 판정선만 0.95 -> 0.90 으로 바뀐다.
# 기존 UB_t95 와 같은 조건으로 맞춘다: pilot 20장, bsearch=5, steps=200, c_init=1000
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
OUT=$E/tau/K0_t90; mkdir -p $OUT
t0=$(date +%s)
CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
  --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only \
  --tau_vae 0.90 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
  --bsearch 5 --c_init 1000 \
  --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
  --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
  > $E/logs/s0_verify.log 2>&1
echo "[s0] K0_t90 = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
echo "S0_DONE $(date)"
