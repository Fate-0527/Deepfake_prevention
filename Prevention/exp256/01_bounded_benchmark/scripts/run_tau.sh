#!/bin/bash
# tau 재선정 스윕 러너.  사용: bash run_tau.sh <TAG> <TAU_VAE> <TAU_ID>
# 로컬 GPU1 전용 — Blackwell 의 벤치마크 스왑과 경합하지 않는다.
set -u
TAG=$1; TV=$2; TI=$3
E=/data2/deepfake/exp256
P=/data2/deepfake/DeepFake_Prevention/Prevention
OUT=$E/tau/$TAG
mkdir -p $OUT $E/logs
n=$(ls $OUT/*.png 2>/dev/null | wc -l)
[ "$n" -ge 20 ] && { echo "[tau] $TAG 완료됨 ($n장)"; exit 0; }
t0=$(date +%s)
echo "[tau] $TAG 시작  tau_vae=$TV tau_id=$TI  $(date '+%H:%M:%S')"
CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python \
  $P/attack_eot_pilot.py \
  --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only \
  --tau_vae $TV --tau_id $TI \
  --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
  --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
  >> $E/logs/tau_$TAG.log 2>&1
echo "[tau] $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
