#!/bin/bash
# Blackwell 결과 회수. V050·V035 둘 다 끌어온다. 로컬 run_cells 는 png+json 있으면 건너뛴다.
set -u
R=/data2/deepfake/exp256/runs/tau_vae_1024
RB=/home/deepfake/exp256_assist/tau_vae_1024
for cell in V050 V035; do mkdir -p $R/out/main/$cell; done
for i in $(seq 1 900); do
  for cell in V050 V035; do
    rsync -a -e "ssh -p 2222 -o ConnectTimeout=20" \
          deepfake@BLACKWELL_HOST:$RB/out/$cell/ $R/out/main/$cell/ 2>/dev/null
  done
  n50=$(ls $R/out/main/V050/*.png 2>/dev/null | wc -l)
  n35=$(ls $R/out/main/V035/*.png 2>/dev/null | wc -l)
  alive=$(ssh -n -p 2222 -o ConnectTimeout=20 deepfake@BLACKWELL_HOST \
          'pgrep -cf "attack_cw[_]unbounded"' 2>/dev/null | head -1)
  [ -z "$alive" ] && alive=0
  echo "[fetch] $(date +%H:%M) V050 $n50/4  V035 $n35/4  원격프로세스=$alive"
  sleep 180
done
