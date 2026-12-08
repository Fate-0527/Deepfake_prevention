#!/bin/bash
# 파일럿 20장에 비교군 보호본을 생성한다. 스텝 계열과 같은 이미지·같은 프로토콜로
# 비교하기 위함이다(본실험 200장과는 이미지가 달라 직접 비교가 안 된다).
set -u
E=/data2/deepfake/exp256
P=/data2/deepfake/DeepFake_Prevention/Prevention
SIM=$HOME/miniforge3/envs/simswap/bin/python
FS=$HOME/miniforge3/envs/faceshield/bin
SRC=$E/pilot/src256
mkdir -p $E/logs

# FaceShield eps 8 / 12 (원 설정: 30 iter, step_size 1)
for eps in 8 12; do
  out=$E/tau/FS$eps
  [ "$(ls $out/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[base] FS$eps 완료됨"; continue; }
  case $eps in 8) PORT=29708;; 12) PORT=29712;; esac
  RAW=$E/pilot/fs_raw_$eps; t0=$(date +%s)
  ( cd $P/iccv25_faceshield && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 $FS/torchrun \
      --nproc_per_node=1 --nnodes=1 --master_addr=127.0.0.1 --master_port=$PORT --node_rank=0 \
      ddpwrapper.py --module 'attack' --seed 7730 \
      --model_path runwayml/stable-diffusion-v1-5 --vae_model_path stabilityai/sd-vae-ft-mse \
      --unet_config utils/unet/unet_config15.json \
      --pretrained_ip_adapter_path utils/unet/ip_adapter/ip-adapter_sd15.bin \
      --image_encoder_path h94/IP-Adapter \
      --pretrained_arcface50_path models/arcface50_checkpoint.tar \
      --pretrained_arcface100_path models/arcface100_checkpoint.tar \
      --save_path $RAW --resize_shape 256 --proj_func l1 --attn_func l2 --attn_threshold 0.2 \
      --arc_func cosine --total_iter 30 --noise_clamp $eps --step_size 1 \
      --image_path $SRC ) >> $E/logs/pilot_fs$eps.log 2>&1
  mkdir -p $out
  for d in $RAW/total_iter30/step_size1.0/noise_clamp$eps/\[*\]; do
    sid=$(basename "$d"|tr -d "[]"); [ -f "$d/protected.png" ] && cp "$d/protected.png" "$out/$sid.png"
  done
  echo "[base] FS$eps = $(ls $out/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
done

# Initiative / Anti-Forgery
for m in init anti; do
  out=$E/tau/$(echo $m|tr a-z A-Z)
  [ "$(ls $out/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[base] $m 완료됨"; continue; }
  t0=$(date +%s); mkdir -p $out
  CUDA_VISIBLE_DEVICES=1 METHOD=$m SRC_DIR=$SRC OUT_DIR=$out EPS=0.05 \
    $SIM $E/prot_baselines.py >> $E/logs/pilot_$m.log 2>&1
  echo "[base] $m = $(ls $out/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
done

# DF-RAP
out=$E/tau/DFRAP
if [ "$(ls $out/*.png 2>/dev/null|wc -l)" -lt 20 ]; then
  python3 - "$E" <<'PY'
import csv, sys, os
E=sys.argv[1]
ids=[l.strip() for l in open(f"{E}/pilot/ids_pilot.txt") if l.strip()]
tg=sorted(f for f in os.listdir(f"{E}/pilot/tgt256") if f.endswith(".png"))
with open(f"{E}/csv/pilot.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["pair_id","source","target"])
    for i,t in zip(ids,tg): w.writerow([i, f"{E}/pilot/src256/{i}.png", f"{E}/pilot/tgt256/{t}"])
PY
  t0=$(date +%s); mkdir -p $out
  CUDA_VISIBLE_DEVICES=1 PAIRS_CSV=$E/csv/pilot.csv OUT=$out \
    $SIM $P/swap_runners/dfrap_batch.py >> $E/logs/pilot_dfrap.log 2>&1
  echo "[base] dfrap = $(ls $out/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
fi
echo "PILOT_BASELINES_DONE $(date)"
