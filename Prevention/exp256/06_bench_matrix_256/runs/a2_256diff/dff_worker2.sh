#!/bin/bash
# A2 — DiffFace 작업자. 사용: dff_worker.sh <GPU>
# 조건 × 8조각(25쌍) 작업을 mkdir 잠금으로 나눠 갖는다. 여러 작업자(여러 GPU) 동시 실행 가능.
# 러너 원본 swap_dfface_pair.sh 그대로(DiffFace env, seed=404 를 실행 시작 시 고정).
# 조각 경계가 모든 조건에서 같으므로 쌍별 잡음 위치가 조건 간 동일하다.
set -u
G=$1
E=/data2/deepfake/exp256; A2=$E/runs/a2_256diff; RUN=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
ORDER="clean o800e8 fs8 fs12 dfrap init anti o800e12 o200e8 cmua"; NCH=8; CH=25
srcdir () { [ "$1" = clean ] && echo "$E/src256/celeba" || echo "$E/prot/celeba/$1"; }
for c in $ORDER; do
  mkdir -p $A2/swaps/diffface/$c
  for k in $(seq 0 $((NCH-1))); do
    T=${c}_k$k; CSV=$A2/work_dff/$T.csv
    [ -f $CSV ] || { head -1 $A2/pairs.csv > $CSV; sed -n "$((2+k*CH)),$((1+(k+1)*CH))p" $A2/pairs.csv >> $CSV; }
    need=0; while IFS=, read -r pid s t; do [ "$pid" = pair_id ] && continue; [ -f $A2/swaps/diffface/$c/$pid.png ] || need=$((need+1)); done < $CSV
    [ $need -eq 0 ] && continue
    mkdir $A2/locks_dff/$T 2>/dev/null || continue          # 다른 작업자가 잡음
    ts=$(date +%s); OC=$A2/work_dff/out_$T; rm -rf $OC
    bash $RUN/swap_dfface_pair.sh $CSV $(srcdir $c) $OC $G >> $A2/logs/diffface_gpu$G.log 2>&1
    n=$(ls $OC/*.png 2>/dev/null | wc -l); mv $OC/*.png $A2/swaps/diffface/$c/ 2>/dev/null
    echo "[diffface/$T gpu$G] $n/$CH장  $(( $(date +%s)-ts ))초  (조건 누계 $(ls $A2/swaps/diffface/$c/*.png 2>/dev/null | wc -l)/200)"
    [ $n -lt $CH ] && { rmdir $A2/locks_dff/$T; echo "[diffface/$T] 미완 — 잠금 해제(재시도 가능)"; }
  done
done
echo "[diffface 작업자 gpu$G] 할 일 없음 — 종료 $(date)"
tot=0; for c in $ORDER; do tot=$((tot+$(ls $A2/swaps/diffface/$c/*.png 2>/dev/null | wc -l))); done
if [ $tot -ge 2000 ] && mkdir $A2/locks_dff/_mailed10 2>/dev/null; then
  { echo "A2 — DiffFace 스왑 완료"; echo; for c in $ORDER; do printf "  %-9s %3d/200\n" "$c" "$(ls $A2/swaps/diffface/$c/*.png 2>/dev/null | wc -l)"; done; } | \
    PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python $E/tools/notify_mail_attach.py "[exp256] A2 diffface 스왑 완료" - >> $A2/logs/mail.log 2>&1
fi
