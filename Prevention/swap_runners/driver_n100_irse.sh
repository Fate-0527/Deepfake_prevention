#!/bin/bash
set -u
# N=100 IRSE 단독 검증 — 공격 4-way 샤딩 (Blackwell)
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
OUT=/tmp/mainexp/protected_irse/celebahq
N=100; NS=4

./check_pins.sh || { python3 notify.py "[DeepFake] ⚠ N=100 중단" "지문 불일치로 시작하지 않았습니다."; exit 1; }
$BW "mkdir -p $OUT" >/dev/null 2>&1
for i in 0 1 2 3; do
  $BW "cd $CS && setsid nohup env CUDA_VISIBLE_DEVICES=0 SHARD=$i NSHARD=$NS \
    STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=irse MERGE=max \
    IRSE_CKPT=/tmp/irse101.tar TAU_VAE=0.10 TAU_ARC=-0.50 EOT_K=4 EOT_MIN=0.25 \
    SRC_DIR=/tmp/mainexp/attack_src/celebahq MASK_DIR=/tmp/mainexp/masks/celebahq OUT_DIR=$OUT \
    $PY attack_ensemble_enc.py > /tmp/mainexp/n100_s$i.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
  sleep 20
done
sleep 120
# 인코더 검증
enc=$($BW "grep -ahoE '^\[(irse|g360|r50|fnet)\]' /tmp/mainexp/n100_s0.log | sort -u | tr -d '[]' | tr '\n' ' '" 2>/dev/null)
if [ "$(echo $enc | tr -d ' ')" != "irse" ]; then
  python3 notify.py "[DeepFake] ⚠ N=100 인코더 불일치 — 중단" "기대 irse, 실제: $enc
결과를 쓰지 마십시오."
  echo "인코더 불일치: $enc"; exit 2
fi
python3 notify.py "[DeepFake] N=100 IRSE 공격 시작" "4-way 샤딩으로 100장 공격을 시작했습니다.
인코더 검증 통과: $enc (g360/r50 미로드)
출력: $OUT (기존 protected_raw 는 건드리지 않음)
예상 2.5시간. 완료 시 다시 알립니다."
echo "공격 시작, 인코더 검증 OK: $enc"

last=-1; stall=0; i=0
while [ $i -lt 400 ]; do
  n=$($BW "ls $OUT/*.json 2>/dev/null|wc -l" 2>/dev/null); n=${n:-0}
  [ "$n" -ge "$N" ] && break
  alive=$($BW "pgrep -fc attack_ensemble_enc" 2>/dev/null); alive=${alive:-0}
  if [ "$alive" -eq 0 ]; then
    python3 notify.py "[DeepFake] ⚠ N=100 공격 프로세스 전멸" "json $n/$N 에서 프로세스가 모두 사라졌습니다. 재시작합니다."
    for k in 0 1 2 3; do
      $BW "cd $CS && setsid nohup env CUDA_VISIBLE_DEVICES=0 SHARD=$k NSHARD=$NS \
        STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=irse MERGE=max \
        IRSE_CKPT=/tmp/irse101.tar TAU_VAE=0.10 TAU_ARC=-0.50 EOT_K=4 EOT_MIN=0.25 \
        SRC_DIR=/tmp/mainexp/attack_src/celebahq MASK_DIR=/tmp/mainexp/masks/celebahq OUT_DIR=$OUT \
        $PY attack_ensemble_enc.py >> /tmp/mainexp/n100_s$k.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
      sleep 15
    done
  fi
  if [ "$n" = "$last" ]; then stall=$((stall+1)); else stall=0; last=$n; fi
  [ $stall -eq 40 ] && { python3 notify.py "[DeepFake] ⚠ N=100 40분 정체" "json $n/$N"; stall=0; }
  sleep 60; i=$((i+1))
done
mkdir -p /data2/deepfake/main_exp/protected/celebahq/ours_irse
rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"$OUT/*" /data2/deepfake/main_exp/protected/celebahq/ours_irse/ 2>/dev/null
g=$(ls /data2/deepfake/main_exp/protected/celebahq/ours_irse/*.png 2>/dev/null|wc -l)
python3 notify.py "[DeepFake] N=100 IRSE 공격 완료" "보호본 $g/$N 장 생성.
$($BW "grep -c 'succ=True' /tmp/mainexp/n100_s0.log" 2>/dev/null) (샤드0 기준) 제약 충족.
스왑 단계로 넘어갑니다."
echo "N100_ATTACK_DONE $g/$N"
