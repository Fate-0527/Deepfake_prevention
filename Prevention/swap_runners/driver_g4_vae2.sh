#!/bin/bash
# 라인업 완성: klein9b_G4 / qwen2509_G4 (17장, 단일 타겟 m1.5) — 순차 실행
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
PY='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

run_and_wait () {  # $1=name  $2=env  $3=script  $4=timeout_min
  $BW "$2 SRC_DIR=/tmp/g4src OUT=/tmp/tauswap/$1_G4 BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 \
      setsid nohup $PY $3 > /tmp/g4vae_$1.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
  i=0
  while [ $i -lt $4 ]; do
    c=$($BW "ls /tmp/tauswap/$1_G4/*.png 2>/dev/null|wc -l" 2>/dev/null)
    [ "${c:-0}" -ge 17 ] && break
    sleep 60; i=$((i+1))
  done
  mkdir -p /data2/deepfake/tauswap/$1_G4
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/tauswap/$1_G4/*" /data2/deepfake/tauswap/$1_G4/ 2>/dev/null
  echo "$1 = $(ls /data2/deepfake/tauswap/$1_G4/*.png 2>/dev/null|wc -l)/17"
}

run_and_wait klein9b   "KLEIN_SIZE=9b" /tmp/klein_swap.py 40
run_and_wait qwen2509  "QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP'" /tmp/qwen_batch_lora.py 90

python3 notify.py "[DeepFake] 라인업 G4 빈칸 완료" "klein9b_G4=$(ls /data2/deepfake/tauswap/klein9b_G4/*.png 2>/dev/null|wc -l)/17
qwen2509_G4=$(ls /data2/deepfake/tauswap/qwen2509_G4/*.png 2>/dev/null|wc -l)/17
라인업 9종 전체 clean/protected 대조 준비 완료."
echo G4_VAE2_DONE
