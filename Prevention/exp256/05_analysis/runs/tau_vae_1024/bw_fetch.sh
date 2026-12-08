#!/bin/bash
# V050 결과 회수 전용. 실행 런치는 이미 끝났으므로 rsync 만 반복한다.
set -u
R=/data2/deepfake/exp256/runs/tau_vae_1024
RB=/home/deepfake/exp256_assist/tau_vae_1024
mkdir -p $R/out/main/V050
for i in $(seq 1 400); do
  rsync -a -e "ssh -p 2222 -o ConnectTimeout=20" \
        deepfake@BLACKWELL_HOST:$RB/out/V050/ $R/out/main/V050/ 2>/dev/null
  n=$(ls $R/out/main/V050/*.png 2>/dev/null | wc -l)
  alive=$(ssh -n -p 2222 -o ConnectTimeout=20 deepfake@BLACKWELL_HOST \
          'pgrep -cf "attack_cw[_]unbounded"' 2>/dev/null | head -1)
  [ -z "$alive" ] && alive=0
  echo "[fetch] $(date +%H:%M) 회수 $n/4  원격실행=$alive"
  [ "$n" -ge 4 ] && { echo "[fetch] V050 완료 $(date)"; break; }
  [ "$alive" = "0" ] && [ "$i" -gt 2 ] && { echo "[fetch] 원격 종료됨 (회수 $n/4) — v050.log 확인"; break; }
  sleep 180
done
