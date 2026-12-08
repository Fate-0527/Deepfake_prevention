#!/bin/bash
# Blackwell 순차 실행 + 로컬에서 메일 알림
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
NOTIFY=./notify.py
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

wait_bw () { # <원격디렉터리> <기대> <이름> <최대분>
  local D=$1 E=$2 N=$3 M=$4 i=0 c=0
  while [ $i -lt $M ]; do
    c=$(timeout 30 $BW "ls $D/*.png 2>/dev/null|wc -l" 2>/dev/null)
    [ "${c:-0}" -ge "$E" ] && break
    sleep 120; i=$((i+2))
  done
  if [ "${c:-0}" -ge "$E" ]; then
    python3 $NOTIFY "[DeepFake] ✅ $N 완료" "$N 완료 ($c/$E 장, Blackwell)"
  else
    local L=$(timeout 30 $BW "grep -vE 'it/s|Loading' /tmp/bwstep.log 2>/dev/null|tail -30" 2>/dev/null)
    python3 $NOTIFY "[DeepFake] ❌ $N 미완료" "$N 이 ${M}분 내 완료되지 않았습니다 ($c/$E)

--- 원격 로그 ---
$L"
  fi
}

# 1) Klein-9B (이미 실행 중이면 대기만)
wait_bw /tmp/regen_klein9b 200 "Klein-9B clean 200" 60

# 2) Qwen2511 (통일 프롬프트)
timeout 60 $BW "cd $CS && rm -rf /tmp/regen_q2511 && QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP' SRC_DIR=$CS/sources_celebahq_full OUT=/tmp/regen_q2511 BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/qwen_batch_lora.py > /tmp/bwstep.log 2>&1 &" 2>/dev/null
wait_bw /tmp/regen_q2511 200 "Qwen2511 clean 200" 300

# 3) Qwen2509 (통일 프롬프트)
timeout 60 $BW "cd $CS && rm -rf /tmp/regen_q2509 && QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP' SRC_DIR=$CS/sources_celebahq_full OUT=/tmp/regen_q2509 BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/qwen_batch_lora.py > /tmp/bwstep.log 2>&1 &" 2>/dev/null
wait_bw /tmp/regen_q2509 200 "Qwen2509 clean 200" 300

python3 $NOTIFY "[DeepFake] Blackwell 큐 종료" "Blackwell VAE 4종 clean 재생성 큐가 모두 종료되었습니다.
Klein-4B / Klein-9B / Qwen2511 / Qwen2509"
