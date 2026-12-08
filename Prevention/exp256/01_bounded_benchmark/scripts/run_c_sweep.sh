#!/bin/bash
# c(힌지 가중치) 스윕 — 낮추면 ②구간에서도 ‖δ‖₂ 가 힘을 써서 더 빨리 수렴하는가.
# tau·스텝을 고정하고 c 만 바꾼다. 200스텝에서 비교해 수렴 속도를 본다.
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
run () {
  local TAG=$1 C=$2 ST=$3
  local OUT=$E/tau/$TAG; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[tau] $TAG 완료됨"; return; }
  local t0=$(date +%s)
  echo "[tau] $TAG 시작  c=$C steps=$ST (tau 0.71/-0.12 고정)  $(date '+%H:%M:%S')"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python \
    $P/attack_eot_pilot.py --eps 8.0 --eot_k 4 --eot_min 0.25 --steps $ST --r50_only \
    --tau_vae 0.71 --tau_id -0.12 --c_vae $C --c_id $C \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 >> $E/logs/tau_$TAG.log 2>&1
  echo "[tau] $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
}
run C50  50  200
run C20  20  200
run C5    5  200
echo "C_SWEEP_DONE $(date)"
