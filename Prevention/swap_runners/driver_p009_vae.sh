#!/bin/bash
set -u
# p009 VAE 4종 clean 재생성 (Blackwell, Stage3 공격과 병행 - 여유 72GB 확인)
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 180 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
PY='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."
$BW "head -1 /tmp/pairs_vggface2hq_bw.csv > /tmp/p009_bw.csv; grep '^p009,' /tmp/pairs_vggface2hq_bw.csv >> /tmp/p009_bw.csv; wc -l < /tmp/p009_bw.csv"
for M in "klein4b:KLEIN_SIZE=4b:/tmp/klein_swap_pair.py" "klein9b:KLEIN_SIZE=9b:/tmp/klein_swap_pair.py" \
         "qwen2511:QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors:/tmp/qwen_batch_lora_pair.py" \
         "qwen2509:QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors:/tmp/qwen_batch_lora_pair.py"; do
  MM=${M%%:*}; EV=$(echo "$M" | cut -d: -f2-); SC=${EV##*:}; EV=${EV%:*}
  EXTRA=""; case $MM in qwen*) EXTRA="BFS_PROMPT='$UP'";; esac
  timeout 1200 ssh -p 2222 deepfake@BLACKWELL_HOST \
    "rm -f /tmp/p009_out_$MM/p009.png; $EV $EXTRA PAIRS_CSV=/tmp/p009_bw.csv OUT=/tmp/p009_out_$MM CUDA_VISIBLE_DEVICES=0 $PY $SC" >>/tmp/p009vae.log 2>&1
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/p009_out_$MM/p009.png /data2/deepfake/main_exp/clean/vggface2hq/$MM/p009.png 2>/dev/null
  echo -n "  $MM: "; [ -f /data2/deepfake/main_exp/clean/vggface2hq/$MM/p009.png ] && echo OK || echo 실패
done
python3 notify.py "[DeepFake] p009 VAE clean 재생성 완료" "$(for m in klein4b klein9b qwen2511 qwen2509; do echo -n "$m=$([ -f /data2/deepfake/main_exp/clean/vggface2hq/$m/p009.png ] && echo O || echo X) "; done)"
echo P009_VAE_DONE
