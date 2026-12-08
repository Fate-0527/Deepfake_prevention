#!/bin/bash
# tau 선정 규칙을 끝까지 적용하기 위한 확인: I1 tau(0.66/-0.30)를 800스텝에서 측정.
# V3 tau(0.71/-0.12)와 같은 스텝·같은 파일럿으로 비교한다.
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
OUT=$E/tau/I1_800; mkdir -p $OUT
[ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] || {
  t0=$(date +%s); echo "[tau] I1_800 시작  tau_vae=0.66 tau_id=-0.30 steps=800  $(date '+%H:%M:%S')"
  CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python \
    $P/attack_eot_pilot.py --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
    --tau_vae 0.66 --tau_id -0.30 \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 >> $E/logs/tau_I1_800.log 2>&1
  echo "[tau] I1_800 = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"; }
echo "I1_800_DONE $(date)"
