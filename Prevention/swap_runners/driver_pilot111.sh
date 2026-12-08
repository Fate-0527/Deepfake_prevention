#!/bin/bash
# λ_v:λ_a:λ_n = 1:1:1 앙상블 파일럿 — VAE 4종에서만 평가 (Blackwell)
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

# 1) 보호본 생성 (1:1:1)
timeout 90 $BW "cd $CS && rm -rf /tmp/pilot111/prot && CUDA_VISIBLE_DEVICES=0 STEPS=200 BSEARCH=3 TAU_VAE=0.10 TAU_ARC=0.10 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=1.0 EOT_K=1 SRC_DIR=/tmp/pilot111/src MASK_DIR=$CS/masks_celebahq OUT_DIR=/tmp/pilot111/prot nohup $PY attack_ensemble.py > /tmp/pilot111/attack.log 2>&1 &" 2>/dev/null
i=0; while [ $i -lt 150 ]; do
  n=$(timeout 30 $BW "ls /tmp/pilot111/prot/*.json 2>/dev/null|wc -l" 2>/dev/null)
  [ "${n:-0}" -ge 15 ] && break; sleep 120; i=$((i+2))
done
python3 notify.py "[DeepFake] 1:1:1 파일럿 - 보호본 $n/15 생성" "λ_v:λ_a:λ_n = 1:1:1 앙상블 보호본 $n/15 생성 완료 (Blackwell)
설정: STEPS=200 BSEARCH=3 TAU_VAE=TAU_ARC=0.10 EOT_K=1
(기존 1:1:2 대비 netArc 가중치만 2.0→1.0)

이제 VAE 4종 스왑을 시작합니다."

# 2) VAE 4종 스왑
for S in 4b 9b; do
  timeout 90 $BW "cd $CS && KLEIN_SIZE=$S SRC_DIR=/tmp/pilot111/prot OUT=/tmp/pilot111/klein$S BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 $PY /tmp/klein_swap.py > /tmp/pilot111/kl$S.log 2>&1" 2>/dev/null
done
for M in 2511:bfs_head_v5_2511_original.safetensors 2509:bfs_head_v4_qwen_image_edit_2509.safetensors; do
  V=${M%%:*}; L=${M##*:}
  timeout 90 $BW "cd $CS && QWEN_MODEL=Qwen/Qwen-Image-Edit-$V BFS_LORA=$L BFS_PROMPT='$UP' SRC_DIR=/tmp/pilot111/prot OUT=/tmp/pilot111/qwen$V BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/qwen_batch_lora.py > /tmp/pilot111/qw$V.log 2>&1 &" 2>/dev/null
  j=0; while [ $j -lt 60 ]; do
    n=$(timeout 30 $BW "ls /tmp/pilot111/qwen$V/*.png 2>/dev/null|wc -l" 2>/dev/null)
    [ "${n:-0}" -ge 15 ] && break; sleep 120; j=$((j+2))
  done
done
# 3) 회수
mkdir -p /data2/deepfake/pilot111
for d in prot klein4b klein9b qwen2511 qwen2509; do
  mkdir -p /data2/deepfake/pilot111/$d
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/pilot111/$d/*" /data2/deepfake/pilot111/$d/ 2>/dev/null
done
# 4) qwen2509_dfrap 벤치마크 재개
timeout 90 $BW "cd $CS && QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP' SRC_DIR=~/bench/prot/dfrap OUT=/tmp/bench/qwen2509_dfrap BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 nohup $PY /tmp/qwen_batch_lora.py > /tmp/bench.log 2>&1 &" 2>/dev/null
python3 notify.py "[DeepFake] 1:1:1 파일럿 스왑 완료 - 지표 측정 대기" "VAE 4종 스왑 완료, 결과 회수됨: /data2/deepfake/pilot111/
qwen2509_dfrap 벤치마크도 재개했습니다.

$(python3 status.py 2>/dev/null)"
