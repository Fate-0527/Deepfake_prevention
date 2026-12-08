#!/bin/bash
# tau_v035_i005 공격 — Blackwell 1칸 실행 후 로컬 회수.
set -u
L=/data2/deepfake/exp256/runs/tau_v035_i005
RB=/home/deepfake/exp256_assist/tau_v035_i005
BW=deepfake@BLACKWELL_HOST
PYB=/home/deepfake/miniforge3/envs/instantid/bin/python
TAG=V035_I005; TV=0.35; TI=0.05
mkdir -p $L/out/main $L/logs
if [ -f "$L/out/main/$TAG/img00000002.png" ]; then echo "[bw] $TAG 이미 있음 — 건너뜀"; exit 0; fi

# 원격 스테이징 — tau_id_070 의 검증된 자산을 그대로 복사(스크립트·src·ids)
ssh -n -p 2222 $BW "mkdir -p $RB/out/$TAG && cp -n /home/deepfake/exp256_assist/tau_id_070/{attack_cw_unbounded.py,differentiable_arcface.py} $RB/ 2>/dev/null; \
  mkdir -p $RB/src && cp -n /home/deepfake/exp256_assist/tau_id_070/src/img00000002.png $RB/src/ 2>/dev/null; \
  printf 'img00000002\n' > $RB/ids_main.txt; md5sum $RB/attack_cw_unbounded.py"

echo "[bw] $TAG (tau_vae=$TV tau_id=$TI) 시작 $(date '+%m-%d %H:%M')"
timeout 30 ssh -n -p 2222 $BW "cd $RB && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 setsid nohup $PYB $RB/attack_cw_unbounded.py \
  --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --bsearch 10 --c_init 1000 --lr 0.003 \
  --seed 7730 --es_patience 8 --es_tol 0.005 --log_steps 0 --r50_only \
  --tau_vae $TV --tau_id $TI --w_vae 1.0 --w_id 1.0 \
  --irse_ckpt $RB/../weights/irse101.tar --r50_onnx $RB/../weights/arcface_w600k_r50.onnx \
  --antelope_root /home/deepfake/Proactive_Defense/InstantID-faceswap \
  --sids_file $RB/ids_main.txt --mapping_path $RB/ids_main.txt \
  --src_img_dir $RB/src --out_dir $RB/out/$TAG --gpu 0 \
  </dev/null > $RB/$TAG.log 2>&1 & exit 0"
sleep 45
for _ in $(seq 1 120); do
  ssh -n -p 2222 -o ConnectTimeout=20 $BW "test -f $RB/out/$TAG/img00000002.json" && break
  sleep 60
done
mkdir -p $L/out/main/$TAG
rsync -a -e "ssh -p 2222" $BW:$RB/out/$TAG/ $L/out/main/$TAG/ 2>/dev/null
scp -P 2222 -q $BW:$RB/$TAG.log $L/logs/$TAG.log 2>/dev/null || true
echo "[bw] $TAG 완료 $(ls $L/out/main/$TAG/*.png 2>/dev/null|wc -l)/1장 $(date '+%m-%d %H:%M')"
