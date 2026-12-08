#!/bin/bash
# Blackwell 합류: EOT 스왑이 끝나기를 기다렸다가 V050 칸을 돌리고, 결과를 계속 회수한다.
# 회수된 이미지는 로컬 run_cells 가 건너뛰므로 자동으로 부하가 나뉜다.
set -u
BW="ssh -p 2222 -o ConnectTimeout=20 deepfake@BLACKWELL_HOST"
R=/data2/deepfake/exp256/runs/tau_vae_1024
RB=/home/deepfake/exp256_assist/tau_vae_1024
PYB=/home/deepfake/miniforge3/envs/instantid/bin/python

echo "[bw] EOT 스왑 종료 대기 $(date)"
while $BW 'pgrep -f "qwen_batch[_]lora_pair" >/dev/null'; do
  echo "[bw] 아직 스왑 중 $(date +%H:%M)"; sleep 120
done
echo "[bw] 스왑 종료 확인 — EOT qwen 결과 회수 $(date)"
mkdir -p /data2/deepfake/exp256/runs/eot_ablate/swaps/qwen2511
rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/eotabl/swaps/qwen2511/ \
      /data2/deepfake/exp256/runs/eot_ablate/swaps/qwen2511/
echo "[bw] EOT qwen 회수 $(ls /data2/deepfake/exp256/runs/eot_ablate/swaps/qwen2511/*.png 2>/dev/null|wc -l)/60"

echo "[bw] V050 시작 $(date)"
ssh -n -p 2222 -o ConnectTimeout=20 deepfake@BLACKWELL_HOST "cd $RB && PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 nohup $PYB $RB/attack_cw_unbounded.py \
  --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --bsearch 10 --c_init 1000 --lr 0.003 \
  --seed 7730 --es_patience 8 --es_tol 0.005 --log_steps 0 --r50_only \
  --tau_id 0.65 --w_vae 1.0 --w_id 1.0 --tau_vae 0.50 \
  --irse_ckpt $RB/../weights/irse101.tar --r50_onnx $RB/../weights/arcface_w600k_r50.onnx \
  --antelope_root /home/deepfake/Proactive_Defense/InstantID-faceswap \
  --sids_file $RB/ids_main.txt --mapping_path $RB/ids_main.txt \
  --src_img_dir $RB/src --out_dir $RB/out/V050 --gpu 0 \
  </dev/null > $RB/v050.log 2>&1 &" 
sleep 10

mkdir -p $R/out/main/V050
echo "[bw] 결과 회수 루프 시작"
for i in $(seq 1 400); do
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:$RB/out/V050/ $R/out/main/V050/ 2>/dev/null
  n=$(ls $R/out/main/V050/*.png 2>/dev/null | wc -l)
  alive=$($BW 'pgrep -cf "attack_cw[_]unbounded"' 2>/dev/null | head -1)
  [ -z "$alive" ] && alive=0
  echo "[bw] $(date +%H:%M) 회수 $n/4  원격실행=$alive"
  [ "$n" -ge 4 ] && { echo "[bw] V050 완료 $(date)"; break; }
  [ "$alive" = "0" ] && [ "$i" -gt 3 ] && { echo "[bw] 원격 프로세스 종료됨 (회수 $n/4) — 로그 확인 필요"; break; }
  sleep 180
done
$BW "tail -5 $RB/v050.log"
echo "[bw] 드라이버 종료 $(date)"
