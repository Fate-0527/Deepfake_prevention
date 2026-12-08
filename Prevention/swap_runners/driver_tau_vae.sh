#!/bin/bash
set -u
# τ_vae 재검증 — 확정 앙상블 손실(ID 3항 + VAE 1항)에서의 포화점.
# 기존 0.10 은 VAE 단독 연구(LAM_ARC=0)에서 승계한 값이라 앙상블에서 재검증이 필요하다.
# 0.10 조건은 절제실험 G3b 를 그대로 재사용한다.
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
O=/data2/deepfake/tauswap
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

# τ_arc 스윕 종료 대기.
# 주의: pgrep 패턴이 이 스크립트를 만든 래퍼 셸의 명령줄과도 일치해 영원히 대기하는 사고가 있었다.
# 프로세스 이름이 아니라 Blackwell GPU 점유로 판정한다.
while true; do
  used=$(timeout 60 ssh -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST \
    'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' 2>/dev/null)
  [ "${used:-99999}" -lt 5000 ] && break
  sleep 300
done
python3 notify.py "[DeepFake] τ_vae 스윕 시작" "τ_arc 스윕 종료를 확인하고 이어서 시작합니다.
V03=0.03 / V05=0.05 / V15=0.15 (0.10 은 G3b 재사용), τ_arc 는 -0.50 고정."

attack () { # $1=태그 $2=TAU_VAE
  $BW "cd $CS && rm -rf /tmp/tv/$1 && mkdir -p /tmp/tv/$1 && setsid nohup env CUDA_VISIBLE_DEVICES=0 \
    STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=irse_g360_r50 MERGE=max \
    IRSE_CKPT=/tmp/irse101.tar R50_ONNX=/tmp/arcface_w600k_r50.onnx TAU_VAE=$2 TAU_ARC=-0.50 \
    EOT_K=4 EOT_MIN=0.25 SRC_DIR=/tmp/idonly20/src MASK_DIR=\$PWD/masks_celebahq OUT_DIR=/tmp/tv/$1 \
    $PY attack_ensemble.py > /tmp/tv/$1.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
  local last=-1 stall=0
  while true; do
    local n=$($BW "ls /tmp/tv/$1/*.json 2>/dev/null|wc -l" 2>/dev/null); n=${n:-0}
    [ "$n" -ge 20 ] && break
    if [ "$n" = "$last" ]; then stall=$((stall+1)); else stall=0; last=$n; fi
    [ $stall -ge 8 ] && { python3 notify.py "[DeepFake] τ_vae $1 정체" "json $n/20"; stall=0; }
    sleep 240
  done
  mkdir -p /data2/deepfake/tau_vae/$1
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/tv/$1/*" /data2/deepfake/tau_vae/$1/ 2>/dev/null
  echo "$1 보호본 $(ls /data2/deepfake/tau_vae/$1/*.png 2>/dev/null|wc -l)"
}

swaps () { # $1=태그
  local C=$1 S=/tmp/tvsrc_$1
  rm -rf $S; mkdir -p $S
  while read i; do cp /data2/deepfake/tau_vae/$C/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
  python3 - "$S" "$C" <<'PY'
import csv,sys,os
s,c=sys.argv[1],sys.argv[2]
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open(f'/tmp/tv_{c}.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'{s}/{i}.png'):
            w.writerow([i,f'{s}/{i}.png','/data2/deepfake/target_candidates/m1.5.png'])
PY
  # VAE 4종 (Blackwell) — 주 관심 대상
  rsync -a -e "ssh -p 2222" $S/ deepfake@BLACKWELL_HOST:/tmp/tvsrc_$C/ 2>/dev/null
  for M in "klein4b:KLEIN_SIZE=4b:/tmp/klein_swap.py" "klein9b:KLEIN_SIZE=9b:/tmp/klein_swap.py" \
           "qwen2511:QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors:/tmp/qwen_batch_lora.py" \
           "qwen2509:QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors:/tmp/qwen_batch_lora.py"; do
    MM=${M%%:*}; REST=${M#*:}; EV=${REST%:*}; SC=${REST##*:}
    EXTRA=""; case $MM in qwen*) EXTRA="BFS_PROMPT='$UP'";; esac
    timeout 5400 ssh -p 2222 deepfake@BLACKWELL_HOST \
      "$EV $EXTRA SRC_DIR=/tmp/tvsrc_$C OUT=/tmp/tvout/${MM}_$C BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 $PY $SC" >>/tmp/tv.log 2>&1
    mkdir -p $O/${MM}_$C
    rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/tvout/${MM}_$C/*" $O/${MM}_$C/ 2>/dev/null
  done
  # ID 경로 감시 2종 (로컬) — τ_vae 변경이 ID 방어를 해치지 않는지 확인
  export CUDA_VISIBLE_DEVICES=0
  PAIRS_CSV=/tmp/tv_$C.csv OUT=$O/simswap_$C   ~/miniforge3/envs/simswap/bin/python swap_simswap_pair.py    >>/tmp/tv.log 2>&1
  PAIRS_CSV=/tmp/tv_$C.csv OUT=$O/inswapper_$C ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py >>/tmp/tv.log 2>&1
  echo "$C: k4=$(ls $O/klein4b_$C/*.png 2>/dev/null|wc -l) k9=$(ls $O/klein9b_$C/*.png 2>/dev/null|wc -l) q11=$(ls $O/qwen2511_$C/*.png 2>/dev/null|wc -l) q09=$(ls $O/qwen2509_$C/*.png 2>/dev/null|wc -l) ss=$(ls $O/simswap_$C/*.png 2>/dev/null|wc -l) ins=$(ls $O/inswapper_$C/*.png 2>/dev/null|wc -l)"
}

for P in "V05:0.05" "V03:0.03" "V15:0.15"; do
  attack ${P%%:*} ${P##*:} && swaps ${P%%:*}
done
python3 notify.py "[DeepFake] τ_vae 스윕 완료" "V03/V05/V15 공격+스왑 완료. G3b(0.10)와 비교 가능."
echo TAU_VAE_DONE
