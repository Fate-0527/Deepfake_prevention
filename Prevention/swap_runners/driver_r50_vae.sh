#!/bin/bash
set -u
# E_R50 VAE 2종 재실행 (앞서 Blackwell 3프로세스 경합으로 OOM)
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
PY='~/Proactive_Defense/envs/protect_image/bin/python'
O=/data2/deepfake/tauswap
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."
# GPU 가 비었는지 먼저 확인 (경합 재발 방지)
while true; do
  used=$(timeout 60 ssh -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST \
    'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' 2>/dev/null)
  [ "${used:-99999}" -lt 5000 ] && break
  echo "GPU 사용 중(${used}MiB) 대기"; sleep 300
done
for M in "klein4b:KLEIN_SIZE=4b:/tmp/klein_swap.py" \
         "qwen2511:QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors:/tmp/qwen_batch_lora.py"; do
  MM=${M%%:*}; REST=${M#*:}; EV=${REST%:*}; SC=${REST##*:}
  EXTRA=""; case $MM in qwen*) EXTRA="BFS_PROMPT='$UP'";; esac
  timeout 5400 ssh -p 2222 deepfake@BLACKWELL_HOST \
    "$EV $EXTRA SRC_DIR=/tmp/essrc_E_R50 OUT=/tmp/esvae/${MM}_E_R50 BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 $PY $SC" >>/tmp/r50vae.log 2>&1
  mkdir -p $O/${MM}_E_R50
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/esvae/${MM}_E_R50/*" $O/${MM}_E_R50/ 2>/dev/null
  n=$(ls $O/${MM}_E_R50/*.png 2>/dev/null|wc -l)
  echo "${MM}_E_R50 = $n/17"
  [ "$n" -lt 17 ] && python3 notify.py "[DeepFake] ⚠ ${MM}_E_R50 실패" "$n/17 만 생성됨.
$(tail -5 /tmp/r50vae.log | cut -c1-300)"
done
python3 notify.py "[DeepFake] E_R50 VAE 재실행 완료" "klein4b=$(ls $O/klein4b_E_R50/*.png 2>/dev/null|wc -l) qwen2511=$(ls $O/qwen2511_E_R50/*.png 2>/dev/null|wc -l) / 17
이로써 단일 인코더 절제 3조건 × 10모델 전량 완료."
echo R50_VAE_DONE
