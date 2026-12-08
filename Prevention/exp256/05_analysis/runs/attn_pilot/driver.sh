#!/bin/bash
# 1) A_TOP45 끝나면 회수 → 2) A_W 실행 → 3) Blackwell 메모리 나면 배치 어텐션 프로브
# pgrep 패턴은 전부 대괄호로 가린다 (2026-11-06 에 세 번 당함)
set -u
L=/data2/deepfake/exp256/runs/attn_pilot
RB=/home/deepfake/exp256_assist/attn_pilot
PYB=/home/deepfake/miniforge3/envs/instantid/bin/python
BW=deepfake@BLACKWELL_HOST
SSH="ssh -n -p 2222 -o ConnectTimeout=20"
mkdir -p $L/out

wait_attack () {
  while $SSH $BW 'pgrep -f "attack_cw[_]attnmask" >/dev/null'; do sleep 120; done
}
fetch () { rsync -a -e "ssh -p 2222" $BW:$RB/out/ $L/out/ 2>/dev/null; }

echo "[drv] A_TOP45 대기 $(date '+%m-%d %H:%M')"
sleep 60; wait_attack; fetch
echo "[drv] A_TOP45 종료 — 회수 $(ls $L/out/A_TOP45/*.png 2>/dev/null|wc -l)장 $(date '+%H:%M')"

echo "[drv] A_W 시작 $(date '+%H:%M')"
timeout 25 ssh -n -p 2222 $BW "cd $RB && PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 setsid nohup $PYB $RB/attack_cw_attnmask.py \
  --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --bsearch 10 --c_init 1000 --lr 0.003 \
  --seed 7730 --es_patience 8 --es_tol 0.005 --log_steps 0 --r50_only \
  --tau_vae 0.20 --tau_id 0.65 --w_vae 1.0 --w_id 1.0 \
  --attn_map_dir $RB/attnmaps --attn_topk 0 --attn_pow 1.0 \
  --irse_ckpt $RB/../weights/irse101.tar --r50_onnx $RB/../weights/arcface_w600k_r50.onnx \
  --antelope_root /home/deepfake/Proactive_Defense/InstantID-faceswap \
  --sids_file $RB/ids.txt --mapping_path $RB/ids.txt \
  --src_img_dir $RB/src --out_dir $RB/out/A_W --gpu 0 \
  </dev/null > $RB/A_W.log 2>&1 & exit 0"
sleep 90; wait_attack; fetch
echo "[drv] A_W 종료 — 회수 $(ls $L/out/A_W/*.png 2>/dev/null|wc -l)장 $(date '+%H:%M')"

echo "[drv] 배치 프로브용 메모리(60GB) 대기 $(date '+%H:%M')"
for i in $(seq 1 480); do
  free=$($SSH $BW 'nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits' 2>/dev/null | head -1)
  [ -z "$free" ] && free=0
  if [ "$free" -ge 62000 ]; then echo "[drv] 여유 ${free}MiB — 프로브 시작 $(date '+%H:%M')"; break; fi
  [ $((i % 10)) -eq 1 ] && echo "[drv] $(date '+%H:%M') 여유 ${free}MiB"
  sleep 300
done
timeout 25 ssh -n -p 2222 $BW 'cd /tmp && setsid nohup bash -c "
 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
 /home/deepfake/Proactive_Defense/envs/protect_image/bin/python /tmp/attn_batch.py \
   /tmp/attnb/pairs.tsv /tmp/attnb_out 10
 echo BATCH_DONE \$(date +%H:%M:%S)" </dev/null > /tmp/attnb/batch.log 2>&1 & exit 0'
echo "[drv] 프로브 런치 $(date '+%H:%M')"
