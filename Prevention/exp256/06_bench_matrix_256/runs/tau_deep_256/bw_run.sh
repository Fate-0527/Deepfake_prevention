#!/bin/bash
# 256 깊은 τ 파일럿 — Blackwell 순차 실행 후 로컬 회수
set -u
L=/data2/deepfake/exp256/runs/tau_deep_256
RB=/home/deepfake/exp256_assist/tau_deep_256
BW=deepfake@BLACKWELL_HOST
PYB=/home/deepfake/miniforge3/envs/instantid/bin/python
CELLS="A_V50:0.50:0.65 B_V35:0.35:0.65 C_V20:0.20:0.65 D_I35:0.65:0.35 E_V35I35:0.35:0.35 F_V20I20:0.20:0.20"
mkdir -p $L/out/main $L/logs
for spec in $CELLS; do
  IFS=: read tag tv ti <<< "$spec"
  echo "[bw] $tag (tau_vae=$tv tau_id=$ti) 시작 $(date '+%m-%d %H:%M')"
  timeout 30 ssh -n -p 2222 $BW "cd $RB && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 setsid nohup $PYB $RB/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --bsearch 10 --c_init 1000 --lr 0.003 \
    --seed 7730 --es_patience 8 --es_tol 0.005 --log_steps 0 --r50_only \
    --tau_vae $tv --tau_id $ti --w_vae 1.0 --w_id 1.0 \
    --irse_ckpt $RB/../weights/irse101.tar --r50_onnx $RB/../weights/arcface_w600k_r50.onnx \
    --antelope_root /home/deepfake/Proactive_Defense/InstantID-faceswap \
    --sids_file $RB/ids_main.txt --mapping_path $RB/ids_main.txt \
    --src_img_dir $RB/src --out_dir $RB/out/$tag --gpu 0 \
    </dev/null > $RB/$tag.log 2>&1 & exit 0"
  sleep 60
  while ssh -n -p 2222 -o ConnectTimeout=20 $BW 'pgrep -f "attack_cw[_]unbounded" >/dev/null'; do sleep 120; done
  mkdir -p $L/out/main/$tag
  rsync -a -e "ssh -p 2222" $BW:$RB/out/$tag/ $L/out/main/$tag/ 2>/dev/null
  scp -P 2222 -q $BW:$RB/$tag.log $L/logs/$tag.log 2>/dev/null || true
  echo "[bw] $tag 완료 $(ls $L/out/main/$tag/*.png 2>/dev/null|wc -l)/5장 $(date '+%H:%M')"
done
echo "[bw] 전체 완료 $(date)"
