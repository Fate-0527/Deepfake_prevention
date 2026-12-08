#!/bin/bash
# tau_id_070 — τ_vae 0.70 고정 × τ_id 사다리. Blackwell 순차 실행 후 로컬 회수.
set -u
L=/data2/deepfake/exp256/runs/tau_id_070
RB=/home/deepfake/exp256_assist/tau_id_070
BW=deepfake@BLACKWELL_HOST
PYB=/home/deepfake/miniforge3/envs/instantid/bin/python
# tag:tau_vae:tau_id
CELLS="V065_I065:0.65:0.65 V070_I070:0.70:0.70 V070_I050:0.70:0.50 V070_I035:0.70:0.35 V070_I020:0.70:0.20 V070_I000:0.70:0.00 V070_Im020:0.70:-0.20"
mkdir -p $L/out/main $L/logs
for spec in $CELLS; do
  IFS=: read tag tv ti <<< "$spec"
  [ -f "$L/out/main/$tag/img00000002.png" ] && { echo "[bw] $tag 이미 있음 — 건너뜀"; continue; }
  echo "[bw] $tag (tau_vae=$tv tau_id=$ti) 시작 $(date '+%m-%d %H:%M')"
  timeout 30 ssh -n -p 2222 $BW "mkdir -p $RB/out/$tag && cd $RB && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 setsid nohup $PYB $RB/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --bsearch 10 --c_init 1000 --lr 0.003 \
    --seed 7730 --es_patience 8 --es_tol 0.005 --log_steps 0 --r50_only \
    --tau_vae $tv --tau_id $ti --w_vae 1.0 --w_id 1.0 \
    --irse_ckpt $RB/../weights/irse101.tar --r50_onnx $RB/../weights/arcface_w600k_r50.onnx \
    --antelope_root /home/deepfake/Proactive_Defense/InstantID-faceswap \
    --sids_file $RB/ids_main.txt --mapping_path $RB/ids_main.txt \
    --src_img_dir $RB/src --out_dir $RB/out/$tag --gpu 0 \
    </dev/null > $RB/$tag.log 2>&1 & exit 0"
  sleep 45
  # 이 칸의 산출물이 나올 때까지 대기 (다른 작업의 프로세스와 섞이지 않도록 파일 기준)
  for _ in $(seq 1 120); do
    ssh -n -p 2222 -o ConnectTimeout=20 $BW "test -f $RB/out/$tag/img00000002.json" && break
    sleep 60
  done
  mkdir -p $L/out/main/$tag
  rsync -a -e "ssh -p 2222" $BW:$RB/out/$tag/ $L/out/main/$tag/ 2>/dev/null
  scp -P 2222 -q $BW:$RB/$tag.log $L/logs/$tag.log 2>/dev/null || true
  echo "[bw] $tag 완료 $(ls $L/out/main/$tag/*.png 2>/dev/null|wc -l)/1장 $(date '+%H:%M')"
done
echo "[bw] 공격 전체 완료 $(date '+%m-%d %H:%M')"
