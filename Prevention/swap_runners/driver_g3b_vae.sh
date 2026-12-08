#!/bin/bash
set -u
# τ_vae 스윕의 기준점(0.10 = G3b)에 VAE 4종 스왑이 없어 보충한다.
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
PY='~/Proactive_Defense/envs/protect_image/bin/python'
O=/data2/deepfake/tauswap
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."
S=/tmp/g3bsrc; rm -rf $S; mkdir -p $S
while read i; do cp /data2/deepfake/abl/G3b/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
rsync -a -e "ssh -p 2222" $S/ deepfake@BLACKWELL_HOST:/tmp/g3bsrc/ 2>/dev/null
echo "소스 $(ls $S/*.png|wc -l)장 전송"
for M in "klein4b:KLEIN_SIZE=4b:/tmp/klein_swap.py" "klein9b:KLEIN_SIZE=9b:/tmp/klein_swap.py" \
         "qwen2511:QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors:/tmp/qwen_batch_lora.py" \
         "qwen2509:QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors:/tmp/qwen_batch_lora.py"; do
  MM=${M%%:*}; REST=${M#*:}; EV=${REST%:*}; SC=${REST##*:}
  EXTRA=""; case $MM in qwen*) EXTRA="BFS_PROMPT='$UP'";; esac
  timeout 5400 ssh -p 2222 deepfake@BLACKWELL_HOST \
    "$EV $EXTRA SRC_DIR=/tmp/g3bsrc OUT=/tmp/g3bout/$MM BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 $PY $SC" >>/tmp/g3bvae.log 2>&1
  mkdir -p $O/${MM}_G3b
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/g3bout/$MM/*" $O/${MM}_G3b/ 2>/dev/null
  echo "  ${MM}_G3b = $(ls $O/${MM}_G3b/*.png 2>/dev/null|wc -l)/17"
done
python3 notify.py "[DeepFake] G3b VAE 보충 완료" "τ_vae 스윕 기준점(0.10) 비교 가능."
echo G3B_VAE_DONE
