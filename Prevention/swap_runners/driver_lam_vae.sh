#!/bin/bash
# λ스윕 VAE 스왑: Klein-4B(빠름) 5비율 -> Qwen2511 5비율
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
PY='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

run () { # <라벨> <원격OUT> <최대분> <커맨드>
  local N="$1" O="$2" M="$3"; shift 3
  $BW "$*" >/dev/null 2>&1 &
  local i=0 c=0
  while [ $i -lt $M ]; do
    c=$($BW "ls $O/*.png 2>/dev/null|wc -l" 2>/dev/null); c=${c:-0}
    [ "$c" -ge 17 ] && break
    sleep 120; i=$((i+2))
  done
  if [ "$c" -ge 17 ]; then python3 notify.py "[DeepFake] ✅ $N" "$N 완료 ($c/17)"
  else python3 notify.py "[DeepFake] ⚠️ $N 미완료" "$N ($c/17, ${M}분 초과)
$($BW "tail -15 /tmp/lamvae.log" 2>/dev/null)"; fi
}
for R in R41 R21 R11 R12 R14; do
  run "Klein4B λ$R" "/tmp/lamswap/klein4b_$R" 40 \
    "KLEIN_SIZE=4b SRC_DIR=/tmp/lamsrc/$R OUT=/tmp/lamswap/klein4b_$R BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/klein_swap.py > /tmp/lamvae.log 2>&1 &"
done
python3 notify.py "[DeepFake] λ스윕 Klein-4B 5비율 완료" "Qwen2511 5비율을 시작합니다."
for R in R41 R21 R11 R12 R14; do
  run "Qwen2511 λ$R" "/tmp/lamswap/qwen2511_$R" 90 \
    "QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP' SRC_DIR=/tmp/lamsrc/$R OUT=/tmp/lamswap/qwen2511_$R BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/qwen_batch_lora.py > /tmp/lamvae.log 2>&1 &"
done
for R in R41 R21 R11 R12 R14; do
  for M in klein4b qwen2511; do
    mkdir -p /data2/deepfake/lamswap/${M}_$R
    rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/lamswap/${M}_$R/*" /data2/deepfake/lamswap/${M}_$R/ 2>/dev/null
  done
done
python3 notify.py "[DeepFake] λ스윕 VAE 스왑 전량 완료" "$(for R in R41 R21 R11 R12 R14; do echo -n "$R: klein=$(ls /data2/deepfake/lamswap/klein4b_$R/*.png 2>/dev/null|wc -l) qwen=$(ls /data2/deepfake/lamswap/qwen2511_$R/*.png 2>/dev/null|wc -l)  "; done)"
echo LAM_VAE_SWAPS_DONE
