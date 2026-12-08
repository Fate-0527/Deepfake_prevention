#!/bin/bash
# A2 — 256 × UniFace × 9조건 × 200장. 러너 원본 그대로(swap_uniface_pair.py, facefusion env).
# facefusion env 의 ORT CUDA 는 libcudnn.so.9 부재로 CPU 로 돈다(결정적, ~2.6초/쌍).
set -u
E=/data2/deepfake/exp256; A2=$E/runs/a2_256diff; RUN=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
CONDS="clean o800e8 fs8 fs12 dfrap init anti o800e12 o200e8"
cnt () { ls "$1"/*.png 2>/dev/null | wc -l; }
srcdir () { [ "$1" = clean ] && echo "" || echo "$E/prot/celeba/$1"; }
t0=$(date +%s); cd $RUN
for c in $CONDS; do
  OUT=$A2/swaps/uniface/$c; SD=$(srcdir $c); ts=$(date +%s); mkdir -p $OUT
  [ "$(cnt $OUT)" -ge 200 ] && { echo "[uniface/$c] 완료됨 — 건너뜀"; continue; }
  env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=$A2/pairs.csv OUT=$OUT ${SD:+SRC_OVERRIDE_DIR=$SD} \
    $HOME/miniforge3/envs/facefusion/bin/python swap_uniface_pair.py >> $A2/logs/uniface.log 2>&1
  echo "[uniface/$c] $(cnt $OUT)/200장  $(( $(date +%s)-ts ))초"
done
echo "[uniface] 전체 완료 $(( ($(date +%s)-t0)/60 ))분"
{ echo "A2 — UniFace 스왑 완료"; echo; for c in $CONDS; do printf "  %-9s %3d/200\n" "$c" "$(cnt $A2/swaps/uniface/$c)"; done; } | \
  PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python $E/tools/notify_mail_attach.py "[exp256] A2 uniface 스왑 완료" - >> $A2/logs/mail.log 2>&1
