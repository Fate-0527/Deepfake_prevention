#!/bin/bash
# c 하한 프로브: 제약이 어디서 깨지는지 고정-c 단발(bsearch=0)로 직접 찾는다.
# 현재 이진탐색은 c_init/2^(bsearch-1) = 62.5 에서 절단되며 전 라운드가 feasible 이라
# 경계를 한 번도 만나지 못했다. 경계를 알면 c_init/bsearch 를 그 위아래로 끼울 수 있다.
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
for C in 62 16 4 1; do
  OUT=$E/tau/CF$C; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[cfloor] c=$C 완료됨"; continue; }
  t0=$(date +%s)
  echo "[cfloor] c=$C 시작 $(date '+%H:%M:%S')"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only \
    --tau_vae 0.95 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
    --bsearch 0 --c_vae $C --c_id $C \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/cfloor_$C.log 2>&1
  echo "[cfloor] c=$C = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
done
touch $E/logs/CFLOOR_DONE
echo "CFLOOR_DONE $(date)"
