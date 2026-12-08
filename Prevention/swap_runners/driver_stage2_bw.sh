#!/bin/bash
# Stage2 Blackwell: VAE 4종 × 2데이터셋 × 100쌍 (Klein 먼저 - 빠름)
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
PY='~/Proactive_Defense/envs/protect_image/bin/python'
run () { # <라벨> <원격OUT> <최대분> <커맨드>
  local N="$1" O="$2" M="$3"; shift 3
  $BW "$*" >/dev/null 2>&1 &
  local i=0 c=0
  while [ $i -lt $M ]; do
    c=$($BW "ls $O/*.png 2>/dev/null|wc -l" 2>/dev/null); c=${c:-0}
    [ "$c" -ge 100 ] && break
    sleep 180; i=$((i+3))
  done
  if [ "$c" -ge 100 ]; then
    python3 notify.py "[DeepFake] Stage2 ✅ $N" "$N 완료 ($c/100)

Stage2 진행: $(for d in celebahq vggface2hq; do for m in klein4b klein9b qwen2511 qwen2509; do echo -n "$d/$m=$($BW "ls /tmp/mainexp/clean/$d/$m/*.png 2>/dev/null|wc -l" 2>/dev/null) "; done; done)"
  else
    python3 notify.py "[DeepFake] Stage2 ⚠️ $N 미완료" "$N ($c/100, ${M}분 초과)
$($BW "tail -20 /tmp/stage2_bw.log" 2>/dev/null)"
  fi
}
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."
for D in celebahq vggface2hq; do
  for SZ in 4b 9b; do
    run "Klein-$SZ / $D" "/tmp/mainexp/clean/$D/klein$SZ" 90 \
      "PAIRS_CSV=/tmp/pairs_${D}_bw.csv OUT=/tmp/mainexp/clean/$D/klein$SZ KLEIN_SIZE=$SZ CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/klein_swap_pair.py > /tmp/stage2_bw.log 2>&1 &"
  done
done
python3 notify.py "[DeepFake] Stage2 Klein 4종 완료" "Klein-4B/9B × 2데이터셋 완료. Qwen 2종을 시작합니다 (예상 13시간)."
for D in celebahq vggface2hq; do
  for M in "2511:bfs_head_v5_2511_original.safetensors" "2509:bfs_head_v4_qwen_image_edit_2509.safetensors"; do
    V=${M%%:*}; L=${M##*:}
    run "Qwen$V / $D" "/tmp/mainexp/clean/$D/qwen$V" 400 \
      "PAIRS_CSV=/tmp/pairs_${D}_bw.csv OUT=/tmp/mainexp/clean/$D/qwen$V QWEN_MODEL=Qwen/Qwen-Image-Edit-$V BFS_LORA=$L CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/qwen_batch_lora_pair.py > /tmp/stage2_bw.log 2>&1 &"
  done
done
for D in celebahq vggface2hq; do for m in klein4b klein9b qwen2511 qwen2509; do
  mkdir -p /data2/deepfake/main_exp/clean/$D/$m
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/mainexp/clean/$D/$m/*" /data2/deepfake/main_exp/clean/$D/$m/ 2>/dev/null
done; done
python3 notify.py "[DeepFake] Stage2 Blackwell(VAE 4종) 전량 완료" "$(for d in celebahq vggface2hq; do echo "[$d]"; for m in klein4b klein9b qwen2511 qwen2509; do echo "  $m=$(ls /data2/deepfake/main_exp/clean/$d/$m/*.png 2>/dev/null|wc -l)/100"; done; done)"
echo STAGE2_BW_DONE
