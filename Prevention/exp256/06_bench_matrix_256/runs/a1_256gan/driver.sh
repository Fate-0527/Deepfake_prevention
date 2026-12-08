#!/bin/bash
# A1 — 256 × {SimSwap, BlendSwap, InstantID} × 9조건(clean+베이스5+Ours3) × 200장
# 러너는 원본 그대로 쓰고 env 로만 제어한다. 조건별 완료 시 로그, 모델 완료 시 메일.
set -u
E=/data2/deepfake/exp256
R=$E/runs/a1_256gan
RUN=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
PAIRS=$R/pairs.csv
CONDS="clean dfrap fs8 fs12 init anti o200e8 o800e8 o800e12"
mkdir -p $R/swaps $R/logs

pyenv () { echo /home/deepfake/miniforge3/envs/$1/bin/python; }
srcdir () { [ "$1" = clean ] && echo "" || echo "$E/prot/celeba/$1"; }

run_model () {   # $1=모델명 $2=env
  local M=$1 ENVN=$2 P; P=$(pyenv $ENVN)
  local t0=$(date +%s)
  for c in $CONDS; do
    local OUT=$R/swaps/$M/$c
    mkdir -p "$OUT"
    local have=$(ls "$OUT"/*.png 2>/dev/null | wc -l)
    [ "$have" -ge 200 ] && { echo "[$M/$c] 완료됨 — 건너뜀"; continue; }
    local SD=$(srcdir $c) ts=$(date +%s)
    cd $RUN
    if [ "$M" = blendswap ]; then
      local ST=$R/stage/$M/$c; mkdir -p "$ST"
      [ "$(ls $ST/*_src.png 2>/dev/null|wc -l)" -ge 200 ] || \
        env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=$PAIRS STAGE=$ST \
          ${SD:+SRC_OVERRIDE_DIR=$SD} $(pyenv instantid) prep_blendswap_pairs.py >> $R/logs/$M.log 2>&1
      # 준비(검출·크롭)는 insightface 가 갖춰진 instantid env 로, 스왑만 blendface env 로.
      # blendface env 에 tqdm 이 없어 insightface import 가 실패하므로 — 환경은 건드리지 않는다.
      PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 STAGE=$ST OUT=$OUT \
        $P swap_blendswap_pair.py >> $R/logs/$M.log 2>&1
    else
      env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=$PAIRS OUT=$OUT \
        ${SD:+SRC_OVERRIDE_DIR=$SD} $P swap_${M}_pair.py >> $R/logs/$M.log 2>&1
    fi
    echo "[$M/$c] $(ls $OUT/*.png 2>/dev/null|wc -l)/200장  $(( $(date +%s)-ts ))초"
  done
  echo "[$M] 전체 완료 $(( ($(date +%s)-t0)/60 ))분"
  { echo "A1 — $M 스왑 완료 ($(( ($(date +%s)-t0)/60 ))분)"; echo
    for c in $CONDS; do printf "  %-9s %3d/200\n" "$c" "$(ls $R/swaps/$M/$c/*.png 2>/dev/null|wc -l)"; done
  } | PYTHONNOUSERSITE=1 $(pyenv instantid) $E/tools/notify_mail_attach.py "[exp256] A1 $M 스왑 완료" - >> $R/logs/mail.log 2>&1
}

echo "=== A1 시작 $(date) ==="
run_model simswap   simswap
run_model blendswap blendface
run_model instantid instantid
echo "=== A1 종료 $(date) ==="
{ echo "A1 (256 × SimSwap/BlendSwap/InstantID × 9조건 × 200장) 전체 완료."; echo
  for M in simswap blendswap instantid; do
    echo "[$M]"; for c in $CONDS; do printf "  %-9s %3d/200\n" "$c" "$(ls $R/swaps/$M/$c/*.png 2>/dev/null|wc -l)"; done
  done
} | PYTHONNOUSERSITE=1 $(pyenv instantid) $E/tools/notify_mail_attach.py "[exp256] A1 전체 완료" - >> $R/logs/mail.log 2>&1
