#!/bin/bash
# Blackwell: VAE 4종 × 방어 4종 벤치마크 스왑 (Klein 먼저 - 빠름)
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
NOTIFY=./notify.py
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

run_wait () { # <이름> <원격OUT> <기대> <최대분> <실행커맨드>
  local N="$1" O="$2" E="$3" M="$4"; shift 4
  timeout 90 $BW "$*" 2>/dev/null
  local i=0 c=0
  while [ $i -lt $M ]; do
    c=$(timeout 30 $BW "ls $O/*.png 2>/dev/null|wc -l" 2>/dev/null)
    [ "${c:-0}" -ge "$E" ] && break
    sleep 180; i=$((i+3))
  done
  if [ "${c:-0}" -ge "$E" ]; then python3 $NOTIFY "[DeepFake] ✅ $N" "$N 완료 ($c/$E)"
  else python3 $NOTIFY "[DeepFake] ⚠️ $N 미완료" "$N ($c/$E, ${M}분 초과)"; fi
}

for DEF in dfrap faceshield ours_t010 ours_t025; do
  for SZ in 4b 9b; do
    run_wait "Klein-$SZ x $DEF" "/tmp/bench/klein${SZ}_${DEF}" 195 90 \
      "cd $CS && KLEIN_SIZE=$SZ SRC_DIR=~/bench/prot/$DEF OUT=/tmp/bench/klein${SZ}_${DEF} BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/klein_swap.py > /tmp/bench.log 2>&1 &"
  done
done
for DEF in dfrap faceshield ours_t010 ours_t025; do
  for M in 2511:bfs_head_v5_2511_original.safetensors 2509:bfs_head_v4_qwen_image_edit_2509.safetensors; do
    V=${M%%:*}; L=${M##*:}
    run_wait "Qwen$V x $DEF" "/tmp/bench/qwen${V}_${DEF}" 195 400 \
      "cd $CS && QWEN_MODEL=Qwen/Qwen-Image-Edit-$V BFS_LORA=$L BFS_PROMPT='$UP' SRC_DIR=~/bench/prot/$DEF OUT=/tmp/bench/qwen${V}_${DEF} BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/qwen_batch_lora.py > /tmp/bench.log 2>&1 &"
  done
done
python3 $NOTIFY "[DeepFake] Blackwell VAE 벤치마크 큐 종료" "VAE 4종 x 방어 4종 = 3,200회 스왑 큐가 종료되었습니다."
