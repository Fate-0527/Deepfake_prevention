#!/bin/bash
# λ 스윕: 앞 3비율 종료 후 나머지 2비율 자동 실행
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
BASE="STEPS=200 BSEARCH=3 LAM_NET=0 IRSE_CKPT=/tmp/irse101.tar TAU_VAE=0.10 TAU_ARC=-0.50 EOT_K=4 EOT_MIN=0.25 ID_MODE=max3 MERGE=max SRC_DIR=/tmp/idonly20/src"
# 1차 3비율 완료 대기
while true; do
  n=$($BW 'ls /tmp/lam/R41/*.json /tmp/lam/R21/*.json /tmp/lam/R11/*.json 2>/dev/null|wc -l' 2>/dev/null)
  [ "${n:-0}" -ge 60 ] && break
  sleep 300
done
python3 notify.py "[DeepFake] λ스윕 1차 완료 (4:1, 2:1, 1:1)" "3비율 x 20장 공격 완료. 나머지 2비율(1:2, 1:4) 시작합니다."
# 2차 2비율
for R in "R12 1 2" "R14 1 4"; do
  set -- $R
  $BW "cd $CS && rm -rf /tmp/lam/$1 && (CUDA_VISIBLE_DEVICES=0 $BASE LAM_VAE=$2 LAM_ARC=$3 MASK_DIR=\$PWD/masks_celebahq OUT_DIR=/tmp/lam/$1 nohup $PY attack_ensemble.py > /tmp/lam/$1.log 2>&1 &)"
done
while true; do
  n=$($BW 'ls /tmp/lam/R12/*.json /tmp/lam/R14/*.json 2>/dev/null|wc -l' 2>/dev/null)
  [ "${n:-0}" -ge 40 ] && break
  sleep 300
done
# 회수
for R in R41 R21 R11 R12 R14; do
  mkdir -p /data2/deepfake/lam/$R
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/lam/$R/*" /data2/deepfake/lam/$R/ 2>/dev/null
done
python3 notify.py "[DeepFake] λ스윕 공격 5비율 전량 완료" "$(for R in R41 R21 R11 R12 R14; do echo -n "$R=$(ls /data2/deepfake/lam/$R/*.png 2>/dev/null|wc -l) "; done)

다음 단계: ID 3종 스왑(로컬) + VAE 2종 스왑(Blackwell)"
echo LAMBDA_ATTACKS_DONE
