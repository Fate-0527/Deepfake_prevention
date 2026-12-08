#!/bin/bash
set -u
# Stage 3 — 확정 손실함수(G3b)로 보호본 생성. 구 max3 보호본은 폐기.
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'

# 0) 누수 조건(max3)으로 만든 구 보호본 폐기
$BW "mv /tmp/mainexp/protected_raw /tmp/mainexp/protected_raw_max3_DISCARDED 2>/dev/null; mkdir -p /tmp/mainexp/protected_raw" >/dev/null 2>&1
python3 notify.py "[DeepFake] Stage3 시작 (G3b)" "확정 손실항: s_id = max(IRSE101_[-1,1], glint360k_r100, w600k_r50)
ID_MODE=irse_g360_r50, tau_arc=-0.50, tau_vae=0.10, lambda 1:1
구 max3 보호본 67장은 평가 인코더 누수로 폐기했습니다."

run_ds () {  # $1=데이터셋 $2=기대 장수
  local D=$1 N=$2
  $BW "cd $CS && mkdir -p /tmp/mainexp/protected_raw/$D && setsid nohup env CUDA_VISIBLE_DEVICES=0 \
    STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=irse_g360_r50 MERGE=max \
    IRSE_CKPT=/tmp/irse101.tar R50_ONNX=/tmp/arcface_w600k_r50.onnx TAU_VAE=0.10 TAU_ARC=-0.50 \
    EOT_K=4 EOT_MIN=0.25 SRC_DIR=/tmp/mainexp/attack_src/$D MASK_DIR=/tmp/mainexp/masks/$D \
    OUT_DIR=/tmp/mainexp/protected_raw/$D \
    $PY attack_ensemble.py > /tmp/mainexp/s3_$D.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
  local last=-1 stall=0
  while true; do
    local n=$($BW "ls /tmp/mainexp/protected_raw/$D/*.json 2>/dev/null|wc -l" 2>/dev/null)
    n=${n:-0}
    [ "$n" -ge "$N" ] && break
    if [ "$n" = "$last" ]; then stall=$((stall+1)); else stall=0; last=$n; fi
    if [ $stall -ge 6 ]; then     # 30분 무진전 = 중단 판정
      python3 notify.py "[DeepFake] Stage3/$D 정체" "json $n/$N 에서 30분 진전 없음.
$($BW "tail -5 /tmp/mainexp/s3_$D.log" 2>/dev/null)"
      stall=0
    fi
    sleep 300
  done
  mkdir -p /data2/deepfake/main_exp/protected/$D/ours
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/mainexp/protected_raw/$D/*" /data2/deepfake/main_exp/protected/$D/ours/ 2>/dev/null
  local g=$(ls /data2/deepfake/main_exp/protected/$D/ours/*.png 2>/dev/null|wc -l)
  python3 notify.py "[DeepFake] Stage3/$D 완료" "보호본 $g/$N 장.
$($BW "grep -c 'succ=True' /tmp/mainexp/s3_$D.log" 2>/dev/null) 건 제약 동시충족."
  echo "$D = $g/$N"
}

run_ds celebahq 100
run_ds vggface2hq 98
python3 notify.py "[DeepFake] Stage3 전량 완료" "celebahq=$(ls /data2/deepfake/main_exp/protected/celebahq/ours/*.png 2>/dev/null|wc -l)
vggface2hq=$(ls /data2/deepfake/main_exp/protected/vggface2hq/ours/*.png 2>/dev/null|wc -l)
Stage4(protected 합성) 로 넘어갑니다."
echo STAGE3_DONE
