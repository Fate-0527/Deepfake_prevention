#!/bin/bash
# inj_probe — Blackwell 스테이징 → 실행 → 회수
set -u
L=/data2/deepfake/exp256/runs/inj_probe
RB=/home/deepfake/exp256_assist/inj_probe
H=deepfake@BLACKWELL_HOST
PYB=/home/deepfake/Proactive_Defense/envs/protect_image/bin/python
ssh -n -p 2222 $H "mkdir -p $RB/out"
rsync -a -e "ssh -p 2222" $L/inj_probe.py $L/cells.csv $H:$RB/
rsync -a -e "ssh -p 2222" $L/src/ $H:$RB/src/
echo "[bw] 시작 $(date '+%m-%d %H:%M')"
ssh -n -p 2222 -o ServerAliveInterval=60 $H \
  "cd $RB && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   $PYB $RB/inj_probe.py --cells $RB/cells.csv --clean $RB/src/clean.png \
   --body $RB/src/_body.png --out $RB/out/inj_probe.json" 2>&1 | tee $L/logs/run.log
rsync -a -e "ssh -p 2222" $H:$RB/out/ $L/out/ 2>/dev/null
echo "[bw] 완료 $(date '+%m-%d %H:%M')  결과 $(ls $L/out/*.json 2>/dev/null|wc -l)"
