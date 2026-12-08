#!/bin/bash
# A1 v2 — 256 × {BlendSwap, InstantID} × 9조건 × 200장 (SimSwap 은 v1 에서 완료)
# v1(driver.sh) 은 simswap 9조건 + blendswap/clean 완료 후 2026-11-10 21:5x 에 중단했다.
# v1 대비 변경:
#   1) BlendSwap 준비 = prep_blendswap_pairs_det.py (원본 + allowed_modules=['detection'])
#      20파일 바이트 동일 검증, 18~25초/쌍 → 0.15초/쌍
#   2) InstantID 를 BlendSwap 과 병렬(GPU1). v1 의 instantid 단계는 실행 불가였다:
#      env=instantid(diffusers 0.40)는 파이프라인과 호환 안 됨, cwd=swap_runners 는 ./checkpoints 없음.
#      → env instantid_official(diffusers 0.25.1), cwd InstantID-faceswap,
#        swap_instantid_pair_seed.py (원본 + 생성 시드 고정 + 검출·인식 모듈만; 재실행 차 최대 1/255)
# 러너 원본은 수정하지 않는다. 조건별 완료 로그, 모델 완료·전체 완료 시 메일.
set -u
E=/data2/deepfake/exp256
R=$E/runs/a1_256gan
RUN=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
IIDPY=/data2/cache/pipeline/envs/instantid_official/bin/python
PAIRS=$R/pairs.csv
CONDS="clean dfrap fs8 fs12 init anti o200e8 o800e8 o800e12"
mkdir -p $R/swaps $R/logs

pyenv () { echo /home/deepfake/miniforge3/envs/$1/bin/python; }
srcdir () { [ "$1" = clean ] && echo "" || echo "$E/prot/celeba/$1"; }
cnt () { ls "$1"/*.png 2>/dev/null | wc -l; }

mail_model () {   # $1=모델 $2=분
  { echo "A1 v2 — $1 스왑 완료 ($2분)"; echo
    for c in $CONDS; do printf "  %-9s %3d/200\n" "$c" "$(cnt $R/swaps/$1/$c)"; done
  } | PYTHONNOUSERSITE=1 $(pyenv instantid) $E/tools/notify_mail_attach.py "[exp256] A1 $1 스왑 완료" - >> $R/logs/mail.log 2>&1
}

run_blendswap () {
  local t0=$(date +%s) c OUT ST SD ts
  for c in $CONDS; do
    OUT=$R/swaps/blendswap/$c; ST=$R/stage/blendswap/$c; SD=$(srcdir $c); ts=$(date +%s)
    mkdir -p "$OUT" "$ST"
    [ "$(cnt $OUT)" -ge 200 ] && { echo "[blendswap/$c] 완료됨 — 건너뜀"; continue; }
    cd $RUN
    [ "$(ls $ST/*_src.png 2>/dev/null | wc -l)" -ge 200 ] || \
      env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=$PAIRS STAGE=$ST ${SD:+SRC_OVERRIDE_DIR=$SD} \
        $(pyenv instantid) $R/prep_blendswap_pairs_det.py >> $R/logs/blendswap.log 2>&1
    env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 STAGE=$ST OUT=$OUT \
      $(pyenv blendface) swap_blendswap_pair.py >> $R/logs/blendswap.log 2>&1
    echo "[blendswap/$c] $(cnt $OUT)/200장  $(( $(date +%s)-ts ))초"
  done
  echo "[blendswap] 전체 완료 $(( ($(date +%s)-t0)/60 ))분"
  mail_model blendswap $(( ($(date +%s)-t0)/60 ))
}

run_instantid () {
  local t0=$(date +%s) c OUT SD ts
  for c in $CONDS; do
    OUT=$R/swaps/instantid/$c; SD=$(srcdir $c); ts=$(date +%s)
    mkdir -p "$OUT"
    [ "$(cnt $OUT)" -ge 200 ] && { echo "[instantid/$c] 완료됨 — 건너뜀"; continue; }
    cd $IID
    env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 IID_SEED=0 PAIRS_CSV=$PAIRS OUT=$OUT ${SD:+SRC_OVERRIDE_DIR=$SD} \
      $IIDPY $R/swap_instantid_pair_seed.py >> $R/logs/instantid.log 2>&1
    echo "[instantid/$c] $(cnt $OUT)/200장  $(( $(date +%s)-ts ))초"
  done
  echo "[instantid] 전체 완료 $(( ($(date +%s)-t0)/60 ))분"
  mail_model instantid $(( ($(date +%s)-t0)/60 ))
}

echo "=== A1 v2 시작 $(date) ==="
run_blendswap & PB=$!
run_instantid & PI=$!
wait $PB $PI
echo "=== A1 v2 종료 $(date) ==="
{ echo "A1 (256 × SimSwap/BlendSwap/InstantID × 9조건 × 200장) 전체 완료."; echo
  for M in simswap blendswap instantid; do
    echo "[$M]"; for c in $CONDS; do printf "  %-9s %3d/200\n" "$c" "$(cnt $R/swaps/$M/$c)"; done
  done
} | PYTHONNOUSERSITE=1 $(pyenv instantid) $E/tools/notify_mail_attach.py "[exp256] A1 전체 완료" - >> $R/logs/mail.log 2>&1
