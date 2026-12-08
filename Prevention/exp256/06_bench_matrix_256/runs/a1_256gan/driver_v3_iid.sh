#!/bin/bash
# A1 v3 — InstantID 만 (BlendSwap·SimSwap 은 v1/v2 에서 9조건 완료).
# v2 대비: swap_instantid_pair_seed_fast.py (인식은 가장 큰 얼굴 하나에만 — 임베딩·kps 동일, 19→3.6초/쌍,
#          시험 3쌍 출력 차 최대 2/255 = 재실행 GPU 잡음 수준). 기존 출력은 러너가 건너뛴다.
set -u
E=/data2/deepfake/exp256
R=$E/runs/a1_256gan
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
IIDPY=/data2/cache/pipeline/envs/instantid_official/bin/python
PAIRS=$R/pairs.csv
CONDS="clean dfrap fs8 fs12 init anti o200e8 o800e8 o800e12"
cnt () { ls "$1"/*.png 2>/dev/null | wc -l; }
srcdir () { [ "$1" = clean ] && echo "" || echo "$E/prot/celeba/$1"; }
MAILPY=/home/deepfake/miniforge3/envs/instantid/bin/python
echo "=== A1 v3 (InstantID) 시작 $(date) ==="
t0=$(date +%s)
for c in $CONDS; do
  OUT=$R/swaps/instantid/$c; SD=$(srcdir $c); ts=$(date +%s); mkdir -p "$OUT"
  [ "$(cnt $OUT)" -ge 200 ] && { echo "[instantid/$c] 완료됨 — 건너뜀"; continue; }
  cd $IID
  env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 IID_SEED=0 PAIRS_CSV=$PAIRS OUT=$OUT ${SD:+SRC_OVERRIDE_DIR=$SD} \
    $IIDPY $R/swap_instantid_pair_seed_fast.py >> $R/logs/instantid.log 2>&1
  echo "[instantid/$c] $(cnt $OUT)/200장  $(( $(date +%s)-ts ))초"
done
echo "[instantid] 전체 완료 $(( ($(date +%s)-t0)/60 ))분"
echo "=== A1 v3 종료 $(date) ==="
{ echo "A1 (256 × SimSwap/BlendSwap/InstantID × 9조건 × 200장) 전체 완료."; echo
  for M in simswap blendswap instantid; do
    echo "[$M]"; for c in $CONDS; do printf "  %-9s %3d/200\n" "$c" "$(cnt $R/swaps/$M/$c)"; done
  done
} | PYTHONNOUSERSITE=1 $MAILPY $E/tools/notify_mail_attach.py "[exp256] A1 전체 완료" - >> $R/logs/mail.log 2>&1
