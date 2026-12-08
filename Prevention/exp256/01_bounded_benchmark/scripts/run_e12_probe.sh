#!/bin/bash
# eps=12 가 eps=8 과 다른 결과를 내는지 파일럿으로 확인. tau 는 동일(0.71/-0.12), 800스텝.
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
OUT=$E/tau/E12; mkdir -p $OUT
[ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] || {
  t0=$(date +%s); echo "[tau] E12 시작  eps=12 tau_vae=0.71 tau_id=-0.12 steps=800  $(date '+%H:%M:%S')"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python \
    $P/attack_eot_pilot.py --eps 12.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
    --tau_vae 0.71 --tau_id -0.12 \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 >> $E/logs/tau_E12.log 2>&1
  echo "[tau] E12 = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"; }
echo "E12_PROBE_DONE $(date)"
