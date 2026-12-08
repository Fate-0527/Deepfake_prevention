#!/bin/bash
# bounded vs original 공정 비교: 같은 τ(0.95/-0.12), 같은 20장, 둘 다 제약 달성 확인.
# 기존 그리드는 두 방식이 서로 다른 깊이의 제약을 풀고 있어 메커니즘 근거가 못 됐다.
# bounded 는 스텝을 넉넉히(800) 줘 달성률을 확보한다. original 은 확정 프로토콜(bsearch=15).
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
# 1) bounded, 같은 τ
OUT=$E/tau/FAIR_bnd; mkdir -p $OUT
if [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -lt 20 ]; then
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_eot_pilot.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
    --tau_vae 0.95 --tau_id -0.12 \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/fair_bnd.log 2>&1
  echo "[fair] bounded = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
fi
# 2) original, 같은 τ, 확정 프로토콜
OUT=$E/tau/FAIR_org; mkdir -p $OUT
if [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -lt 20 ]; then
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 400 --r50_only \
    --tau_vae 0.95 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
    --bsearch 15 --c_init 1000 \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/fair_org.log 2>&1
  echo "[fair] original = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
fi
echo "FAIR_DONE $(date)"
