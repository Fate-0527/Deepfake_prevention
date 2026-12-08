#!/bin/bash
# t200 본 단계 (벤치마크: clean + 비교군 6종, 테스트셋 200쌍). 파일럿(PILOT_DONE) 뒤에만 돈다.
#   2단계 보호본   : CMUA 를 보충 52쌍에 (다른 비교군 5종은 보충 52쌍에 이미 있음, 교체쌍은 파일럿에서 생성)
#   3단계 로컬 스왑 : 보충 52쌍 × 7조건 × {SimSwap, BlendSwap, InstantID, UniFace, DiffFace}
#                    + DiffSwap 테스트셋 200쌍 배치 × 6조건(clean 은 파일럿) → 표준 트리 병합
#   4단계 DiT      : 보충 52쌍 × CMUA × 4모델 (Blackwell, 3단계와 병렬)
#   5단계 채점·표  : score_t200.py (0~3줄) → results/t200/ 표 4종
# 단계마다 메일. 기존 결과는 덮어쓰지 않는다(병합은 없는 파일만, 목록 기록).
set -u
E=/data2/deepfake/exp256; T=$E/runs/t200; L=$T/logs/main.log
P=/data2/deepfake/DeepFake_Prevention/Prevention; RUN=$P/swap_runners
A1=$E/runs/a1_256gan; A2=$E/runs/a2_256diff
IID=$P/Instant/InstantID-faceswap; IIDPY=/data2/cache/pipeline/envs/instantid_official/bin/python
PYF=/data2/cache/pipeline/envs/frscore/bin/python; MAILPY=$HOME/miniforge3/envs/instantid/bin/python
pyenv () { echo $HOME/miniforge3/envs/$1/bin/python; }
SUP=$T/lists/sup52_ids.txt; SUPP=$T/lists/sup52_pairs.csv; TIDS=$T/lists/test200_ids.txt
BASE="dfrap fs8 fs12 init anti cmua"; CONDS="clean $BASE"; DIT="klein9b klein4b qwen2511 qwen2509"
MODELS="simswap blendswap uniface instantid diffswap diffface qwen2509 qwen2511 klein4b klein9b"
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $L; }
srcdir () { [ "$1" = clean ] && echo "" || echo "$E/prot/celeba/$1"; }
cntids () { local d=$1 f=$2 n=0 s; for s in $(cat $f); do [ -f $d/$s.png ] && n=$((n+1)); done; echo $n; }
mail () { PYTHONNOUSERSITE=1 $MAILPY $E/tools/notify_mail_attach.py "$1" "$2" "${@:3}" >> $T/logs/mail.log 2>&1; }
[ -f $T/PILOT_DONE ] || { log "ABORT 파일럿 미통과"; exit 1; }
bash $RUN/check_pins.sh >> $L 2>&1 || { log "ABORT 지문 불일치"; exit 1; }
T0=$(date +%s); log "=== t200 본 단계 시작 ==="

# ── 2단계 보호본 ─────────────────────────────────────────────────────────────
t0=$(date +%s)
env CUDA_VISIBLE_DEVICES= IDS_FILE=$SUP PYTHONNOUSERSITE=1 $PYF $T/prot_cmua256_ids.py >> $T/logs/main_prot.log 2>&1
bad=0; { echo "t200 2단계(보호본) 완료 — $(( $(date +%s)-t0 ))초"; echo; echo "테스트셋 200쌍 기준 보유 수:"
  for c in $BASE; do n=$(cntids $E/prot/celeba/$c $TIDS); printf "  %-6s %3d/200\n" $c $n; [ $n -eq 200 ] || bad=1; done
  echo; tail -1 $T/logs/main_prot.log; } > $T/logs/stage2_mail.txt
cat $T/logs/stage2_mail.txt >> $L
mail "[exp256] t200 2단계 보호본 완료$([ $bad = 0 ] || echo ' ⚠확인필요')" $T/logs/stage2_mail.txt
[ $bad = 0 ] || { log "ABORT 보호본 부족"; exit 1; }

# ── 4단계 DiT (Blackwell) — 3단계와 병렬 ──────────────────────────────────────
stage4 () {
  local t0=$(date +%s) D=$T/dit_sup52 m s ok=1
  mkdir -p $D/prot/main/cmua
  for s in $(cat $SUP); do ln -f $E/prot/celeba/cmua/$s.png $D/prot/main/cmua/$s.png; done
  for m in $DIT; do mkdir -p $D/swaps/$m/clean            # clean 은 이미 있다 → 미리 걸어 두면 run_cidr_cells 가 건너뛴다
    for s in $(cat $SUP); do ln -f $E/swaps/celeba/clean/$m/$s.png $D/swaps/$m/clean/$s.png; done; done
  $PYF - "$D" "$SUP" "$SUPP" <<'PY'
import json, sys
D, IDS, PAIRS = sys.argv[1:4]
json.dump({"name": "t200_sup52", "out_root": f"{D}/prot", "ids_file": IDS, "pairs_canon": PAIRS,
           "cells": [{"tag": "cmua"}], "pilot": {"cells": [], "ids_file": IDS}}, open(f"{D}/config.json", "w"), indent=1)
PY
  for m in $DIT; do local ts=$(date +%s)
    $PYF $E/run_cidr_cells.py $D/config.json main $m >> $T/logs/main_dit.log 2>&1
    log "[4] $m cmua $(cntids $D/swaps/$m/cmua $SUP)/52  $(( $(date +%s)-ts ))초"; done
  local M=$T/merged_files_dit.txt; : > $M
  for m in $DIT; do mkdir -p $E/swaps/celeba/cmua/$m
    for s in $(cat $SUP); do f=$D/swaps/$m/cmua/$s.png; g=$E/swaps/celeba/cmua/$m/$s.png
      if [ ! -f $f ]; then ok=0; elif [ -e $g ]; then cmp -s $f $g || ok=0; else cp $f $g; echo $g >> $M; fi; done; done
  { echo "t200 4단계(DiT × CMUA, 보충 52쌍) 완료 — $(( ($(date +%s)-t0)/60 ))분"; echo; echo "테스트셋 200쌍 기준 DiT 스왑 보유 수:"
    for m in $DIT; do printf "  %-9s" $m; for c in $CONDS; do printf " %s %3d" $c "$(cntids $E/swaps/celeba/$c/$m $TIDS)"; done; echo; done
    echo; echo "병합 $(wc -l < $M)장 (목록 $M)"; } > $T/logs/stage4_mail.txt
  cat $T/logs/stage4_mail.txt >> $L
  mail "[exp256] t200 4단계 DiT 완료$([ $ok = 1 ] || echo ' ⚠확인필요')" $T/logs/stage4_mail.txt
  [ $ok = 1 ] && date > $T/STAGE4_DONE
}

# ── 3단계 로컬 스왑 ───────────────────────────────────────────────────────────
# DiffFace: 보충 52쌍을 13쌍 조각 4개로(조건마다 같은 조각 → 같은 잡음), mkdir 잠금 작업 큐로 GPU 2장이 나눠 갖는다.
mkdir -p $T/lists/dff $T/locks_dff
for k in 0 1 2 3; do { echo "pair_id,source,target"; tail -n +2 $SUPP | sed -n "$((1+13*k)),$((13*(k+1)))p"; } > $T/lists/dff/k$k.csv; done
dff_worker () {    # $1 = GPU
  local G=$1 c k J CSV SD O n ts
  for c in $CONDS; do for k in 0 1 2 3; do
    J=${c}_k$k; CSV=$T/lists/dff/k$k.csv; mkdir $T/locks_dff/$J 2>/dev/null || continue
    SD=$( [ $c = clean ] && echo $E/src256/celeba || echo $E/prot/celeba/$c ); ts=$(date +%s)
    O=$T/work_dff/out_$J; rm -rf $O; bash $RUN/swap_dfface_pair.sh $CSV $SD $O $G >> $T/logs/main_diffface_gpu$G.log 2>&1
    mkdir -p $T/swaps/diffface/$c; n=$(ls $O/*.png 2>/dev/null | wc -l); mv $O/*.png $T/swaps/diffface/$c/ 2>/dev/null
    log "[3] diffface/$J gpu$G ${n}/13  $(( $(date +%s)-ts ))초"
    [ $n -lt 13 ] && { rmdir $T/locks_dff/$J; log "  ⚠ diffface/$J 미완 — 잠금 해제"; }
  done; done
}
gpu1_chain () {
  local c SD O ST ts
  for c in $CONDS; do SD=$(srcdir $c); O=$T/swaps/simswap/$c; mkdir -p $O; ts=$(date +%s)
    ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 PAIRS_CSV=$SUPP OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
        $(pyenv simswap) swap_simswap_pair.py ) >> $T/logs/main_simswap.log 2>&1
    log "[3] simswap/$c $(cntids $O $SUP)/52  $(( $(date +%s)-ts ))초"; done
  for c in $CONDS; do SD=$(srcdir $c); O=$T/swaps/blendswap/$c; ST=$T/stage/blendswap_sup52/$c; mkdir -p $O $ST; ts=$(date +%s)
    ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 PAIRS_CSV=$SUPP STAGE=$ST ${SD:+SRC_OVERRIDE_DIR=$SD} \
        $(pyenv instantid) $A1/prep_blendswap_pairs_det.py && \
      env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 STAGE=$ST OUT=$O $(pyenv blendface) swap_blendswap_pair.py ) >> $T/logs/main_blendswap.log 2>&1
    log "[3] blendswap/$c $(cntids $O $SUP)/52  $(( $(date +%s)-ts ))초"; done
  for c in $CONDS; do SD=$(srcdir $c); O=$T/swaps/instantid/$c; mkdir -p $O; ts=$(date +%s)
    ( cd $IID && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 IID_SEED=0 PAIRS_CSV=$SUPP OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
        $IIDPY $A1/swap_instantid_pair_seed_fast.py ) >> $T/logs/main_instantid.log 2>&1
    log "[3] instantid/$c $(cntids $O $SUP)/52  $(( $(date +%s)-ts ))초"; done
  for c in $BASE; do ts=$(date +%s); bash $T/diffswap_t200.sh 1 $c >> $T/logs/main_diffswap.log 2>&1
    log "[3] diffswap/$c(200쌍 배치) $(cntids $T/swaps/diffswap/$c $TIDS)/200  $(( $(date +%s)-ts ))초"; done
  dff_worker 1
}
cpu_chain () {
  local c SD O ts
  for c in $CONDS; do SD=$(srcdir $c); O=$T/swaps/uniface/$c; mkdir -p $O; ts=$(date +%s)
    ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=$SUPP OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
        $(pyenv facefusion) swap_uniface_pair.py ) >> $T/logs/main_uniface.log 2>&1
    log "[3] uniface/$c $(cntids $O $SUP)/52  $(( $(date +%s)-ts ))초"; done
}
stage4 & S4=$!
t3=$(date +%s)
gpu1_chain & G1=$!; dff_worker 0 & G0=$!; cpu_chain & C0=$!
wait $G1 $G0 $C0
M=$T/merged_files_local.txt; : > $M; ok=1
for c in $CONDS; do for s in $(cat $SUP); do
  for m in simswap blendswap instantid; do f=$T/swaps/$m/$c/$s.png; g=$A1/swaps/$m/$c/$s.png
    if [ ! -f $f ]; then ok=0; elif [ -e $g ]; then cmp -s $f $g || ok=0; else cp $f $g; echo $g >> $M; fi; done
  for m in uniface diffface; do f=$T/swaps/$m/$c/$s.png; g=$A2/swaps/$m/$c/$s.png
    if [ ! -f $f ]; then ok=0; elif [ -e $g ]; then cmp -s $f $g || ok=0; else cp $f $g; echo $g >> $M; fi; done
done; done
{ echo "t200 3단계(로컬 스왑) 완료 — $(( ($(date +%s)-t3)/60 ))분"; echo; echo "테스트셋 200쌍 기준 보유 수 (조건: $CONDS):"
  for m in simswap blendswap instantid; do printf "  %-9s" $m; for c in $CONDS; do printf " %3d" "$(cntids $A1/swaps/$m/$c $TIDS)"; done; echo; done
  for m in uniface diffface; do printf "  %-9s" $m; for c in $CONDS; do printf " %3d" "$(cntids $A2/swaps/$m/$c $TIDS)"; done; echo; done
  printf "  %-9s" diffswap; for c in $CONDS; do printf " %3d" "$(cntids $T/swaps/diffswap/$c $TIDS)"; done; echo "  (테스트셋 200쌍 배치 재실행)"
  echo; echo "표준 트리 병합 $(wc -l < $M)장 (목록 $M)"; } > $T/logs/stage3_mail.txt
cat $T/logs/stage3_mail.txt >> $L
mail "[exp256] t200 3단계 로컬 스왑 완료$([ $ok = 1 ] || echo ' ⚠확인필요')" $T/logs/stage3_mail.txt
[ $ok = 1 ] && date > $T/STAGE3_DONE
wait $S4

# ── 5단계 채점·표 ─────────────────────────────────────────────────────────────
[ -f $T/STAGE3_DONE ] && [ -f $T/STAGE4_DONE ] || { log "ABORT 3·4단계 미완 — 채점 안 함"; exit 1; }
t5=$(date +%s); S=$T/score; mkdir -p $S; k=0
for m in $MODELS; do
  env CUDA_VISIBLE_DEVICES= SCORE_THREADS=2 OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE PYTHONNOUSERSITE=1 \
    taskset -c $((2*k)),$((2*k+1)) $PYF -I $T/score_t200.py swap $S/$m.csv $m > $S/log_$m.txt 2>&1 &
  k=$((k+1)); done
env CUDA_VISIBLE_DEVICES= SCORE_THREADS=2 PYTHONNOUSERSITE=1 taskset -c 20,21 $PYF -I $T/score_t200.py prot $S/prot.csv > $S/log_prot.txt 2>&1 &
wait
mkdir -p $E/results/t200
env CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 $PYF -I $T/score_t200.py report $E/results/t200/metrics $S/*.csv >> $L 2>&1
$(pyenv comfy) $T/make_t200_tables.py >> $L 2>&1
{ echo "t200 5단계(채점·표) 완료 — $(( ($(date +%s)-t5)/60 ))분, 전체 $(( ($(date +%s)-T0)/60 ))분"; echo
  echo "테스트셋 200쌍 · 10모델 · clean + 비교군 6종. 표 파일: $E/results/t200/"; echo
  cat $E/results/t200/table3_ism_cidr.md 2>/dev/null; } > $T/logs/stage5_mail.txt
mail "[exp256] t200 5단계 채점·표 완료 (벤치마크 완성)" $T/logs/stage5_mail.txt $E/results/t200/table*.png $E/results/t200/table*.md
log "=== t200 본 단계 종료 $(( ($(date +%s)-T0)/60 ))분 ==="
date > $T/MAIN_DONE
