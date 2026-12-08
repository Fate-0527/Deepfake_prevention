#!/bin/bash
# 보충 쌍(val/ids_extra.txt)에 비교군 5종 보호본을 만들고, clean 포함 6조건 × DiT 4종 스왑을 돌려
# 기존 표준 트리(prot/celeba/<조건>/, swaps/celeba/<조건>/<모델>/)에 합친다.
# 명령은 run_main.sh / fs_redo.sh 와 같다 (원 코드·기본 설정). 입력만 50장 폴더로 바꾼다.
#   사용: build_extra_baselines.sh prot [GPU]   — 보호본 (로컬)
#         build_extra_baselines.sh swap         — 스왑 (Blackwell) + 표준 트리 병합
set -u
STEP=$1; G=${2:-1}
E=/data2/deepfake/exp256
P=/data2/deepfake/DeepFake_Prevention/Prevention
FS=/home/deepfake/miniforge3/envs/faceshield/bin
SIM=$HOME/miniforge3/envs/simswap/bin/python
PY=/data2/cache/pipeline/envs/frscore/bin/python
IDS=$E/val/ids_extra.txt
STG=$E/.extra
L=$E/logs/extra_baselines.log
mkdir -p $STG/src $E/logs
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $L; }
N=$(grep -c . $IDS)
cnt () { local c=0; for s in $(cat $IDS); do [ -f "$1/$s.png" ] && c=$((c+1)); done; echo $c; }

if [ "$STEP" = prot ]; then
  for s in $(cat $IDS); do [ -f $STG/src/$s.png ] || ln $E/src256/celeba/$s.png $STG/src/$s.png; done
  log "=== 비교군 보호본 (보충 $N장, GPU$G) ==="
  for eps in 8 12; do
    OUT=$E/prot/celeba/fs$eps
    [ "$(cnt $OUT)" -ge "$N" ] && { log "fs$eps 완료됨"; continue; }
    RAW=$E/fs_raw/celeba_${eps}_extra; PORT=$((29620+eps)); t0=$(date +%s)
    ( cd $P/iccv25_faceshield && CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=1 $FS/torchrun \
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
        --image_path $STG/src ) >> $L 2>&1
    for d in $RAW/total_iter30/step_size1.0/noise_clamp$eps/\[*\]; do
      sid=$(basename "$d" | tr -d "[]"); [ -f "$d/protected.png" ] && cp "$d/protected.png" "$OUT/$sid.png"
    done
    log "[prot] fs$eps/celeba_extra = $(cnt $OUT)/$N ($(( $(date +%s)-t0 ))s)"
  done
  for m in init anti; do
    OUT=$E/prot/celeba/$m
    [ "$(cnt $OUT)" -ge "$N" ] && { log "$m 완료됨"; continue; }
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$G METHOD=$m SRC_DIR=$STG/src OUT_DIR=$OUT EPS=0.05 $SIM $E/prot_baselines.py >> $L 2>&1
    log "[prot] $m/celeba_extra = $(cnt $OUT)/$N ($(( $(date +%s)-t0 ))s)"
  done
  OUT=$E/prot/celeba/dfrap
  if [ "$(cnt $OUT)" -lt "$N" ]; then
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$G PAIRS_CSV=$E/csv/pairs_extra_celeba.csv OUT=$OUT \
      $SIM $P/swap_runners/dfrap_batch.py >> $L 2>&1
    log "[prot] dfrap/celeba_extra = $(cnt $OUT)/$N ($(( $(date +%s)-t0 ))s)"
  fi
  bad=0; for c in fs8 fs12 init anti dfrap; do n=$(cnt $E/prot/celeba/$c); [ "$n" -ge "$N" ] || bad=1; log "  $c $n/$N"; done
  [ $bad = 0 ] && date > $STG/PROT_DONE && log "비교군 보호본 완료"
  exit $bad
fi

if [ "$STEP" = swap ]; then
  [ -f $STG/PROT_DONE ] || { log "보호본 미완 — 스왑 안 함"; exit 1; }
  CFG=$E/runs/extra_base/config.json
  mkdir -p $E/runs/extra_base
  $PY - "$E" "$CFG" <<'PYEOF'
import json, os, sys
E, CFG = sys.argv[1:3]
R = os.path.dirname(CFG)
ids = [l.strip() for l in open(f"{E}/val/ids_extra.txt") if l.strip()]
for c in ("fs8", "fs12", "init", "anti", "dfrap"):          # run_cidr_cells 는 <out_root>/main/<칸>/ 을 읽는다
    d = f"{R}/prot/main/{c}"; os.makedirs(d, exist_ok=True)
    for s in ids:
        if not os.path.exists(f"{d}/{s}.png"): os.link(f"{E}/prot/celeba/{c}/{s}.png", f"{d}/{s}.png")
json.dump({"name": "extra_base", "out_root": f"{R}/prot", "ids_file": f"{E}/val/ids_extra.txt",
           "pairs_canon": f"{E}/csv/pairs_extra_celeba.csv",
           "cells": [{"tag": c} for c in ("fs8", "fs12", "init", "anti", "dfrap")],
           "pilot": {"cells": [], "ids_file": f"{E}/val/ids_extra.txt"}},
          open(CFG, "w"), ensure_ascii=False, indent=1)
print("스왑 config 작성")
PYEOF
  ok=1
  for m in klein9b klein4b qwen2511 qwen2509; do
    log "=== [스왑] 보충 쌍 / $m — clean + 비교군 5종 ==="
    $PY $E/run_cidr_cells.py $CFG main $m >> $L 2>&1 || ok=0
    for c in clean fs8 fs12 init anti dfrap; do             # 표준 트리에 합친다 (기존 파일은 건드리지 않음)
      D=$E/swaps/celeba/$c/$m; mkdir -p $D
      for s in $(cat $IDS); do
        src=$E/runs/extra_base/swaps/$m/$c/$s.png
        [ -f "$src" ] && [ ! -f "$D/$s.png" ] && cp "$src" "$D/$s.png"
      done
      n=$(cnt $D); log "  swaps/celeba/$c/$m 보충 $n/$N"; [ "$n" -ge "$N" ] || ok=0
    done
  done
  [ $ok = 1 ] && date > $STG/SWAP_DONE && log "비교군 스왑 완료"
  exit $((1-ok))
fi
