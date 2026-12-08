#!/bin/bash
# [2026-09-27] FaceShield 재실행 — GPU1 전용
#   (1) fs8/celeba 미완 118장  (2) fs12/celeba 200장  (3) fs12/vgg 200장
#   원 스크립트의 포트 버그(2960$eps -> 296012) 수정: eps 별 고정 포트 사용
set -u
E=/data2/deepfake/exp256
P=/data2/deepfake/DeepFake_Prevention/Prevention
FS=/home/deepfake/miniforge3/envs/faceshield/bin

run_fs () {   # $1=데이터셋라벨  $2=eps  $3=입력디렉터리  $4=출력디렉터리  $5=포트  $6=RAW태그
  local ds=$1 eps=$2 IN=$3 OUT=$4 PORT=$5 TAG=$6
  local n_in=$(ls $IN/*.png 2>/dev/null | wc -l)
  [ "$n_in" -gt 0 ] || { echo "[fs] $TAG 입력 없음 — 건너뜀"; return; }
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)" -lt 18000 ]; do
    echo "[fs] GPU1 대기 ($(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)MiB) $(date +%H:%M)"; sleep 300
  done
  local RAW=$E/fs_raw/$TAG t0=$(date +%s)
  echo "[fs] $TAG 시작 (입력 ${n_in}장, 포트 $PORT) $(date)"
  ( cd $P/iccv25_faceshield && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 $FS/torchrun \
      --nproc_per_node=1 --nnodes=1 --master_addr=127.0.0.1 --master_port=$PORT --node_rank=0 \
      ddpwrapper.py --module 'attack' --seed 7730 \
      --model_path runwayml/stable-diffusion-v1-5 --vae_model_path stabilityai/sd-vae-ft-mse \
      --unet_config utils/unet/unet_config15.json \
      --pretrained_ip_adapter_path utils/unet/ip_adapter/ip-adapter_sd15.bin \
      --image_encoder_path h94/IP-Adapter \
      --pretrained_arcface50_path models/arcface50_checkpoint.tar \
      --pretrained_arcface100_path models/arcface100_checkpoint.tar \
      --save_path $RAW \
      --resize_shape 256 --proj_func l1 --attn_func l2 --attn_threshold 0.2 --arc_func cosine \
      --total_iter 30 --noise_clamp $eps --step_size 1 \
      --image_path $IN ) >> $P/exp256_fs_redo.log 2>&1
  mkdir -p $OUT; local c=0
  for d in $RAW/total_iter30/step_size1.0/noise_clamp$eps/\[*\]; do
    local sid=$(basename "$d" | tr -d "[]")
    [ -f "$d/protected.png" ] && cp "$d/protected.png" "$OUT/$sid.png" && c=$((c+1))
  done
  echo "[fs] $TAG = $(ls $OUT/*.png 2>/dev/null | wc -l)/200 (이번에 $c장, $(( $(date +%s)-t0 ))s)"
}

run_fs celeba 8  $E/src256/celeba_missing $E/prot/celeba/fs8  29608 celeba_8_redo
run_fs celeba 12 $E/src256/celeba          $E/prot/celeba/fs12 29612 celeba_12
run_fs vgg    12 $E/src256/vgg             $E/prot/vgg/fs12    29613 vgg_12

echo "[fs] 최종 상태"
for ds in celeba vgg; do
  printf "  %-7s" $ds
  for t in ours8 ours12 fs8 fs12; do printf " %s=%-3s" $t $(ls $E/prot/$ds/$t/*.png 2>/dev/null | wc -l); done
  echo
done
echo "FS_REDO_DONE $(date)"
