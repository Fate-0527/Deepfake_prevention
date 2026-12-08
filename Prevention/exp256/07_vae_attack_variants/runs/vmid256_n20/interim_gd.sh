#!/bin/bash
# vmid256_n20 중간 보고 (11-17 05:55 추가) — GAN·Diff 6모델만, DiT 스왑(Blackwell ~7시간)을 기다리지 않고 먼저 표·그리드·메일.
# 왜: 공격이 실측 ~28분/건(3개 동시)이라 공격 끝 ~11-18 04시, DiT 끝 ~11-18 정오 → 사용자가 아침에 볼 것이 없음.
# 최종 체인(after_vn3.sh)과 출력이 겹치지 않게 전부 별도 폴더:
#   장별 CSV  results/vmid256_n20_gd/          (최종은 results/vmid256_n20/)
#   표·요약   results/cmp10_vmid/n20_gd/       (최종은 cmp10_vmid/n20/)
#   그리드    runs/vmid256_n20/grids/interim_gd/ (최종은 grids/by_model/ — make_grid5 는 덮어쓰기 검사가 없어서 폴더를 나눔)
# 채점·표·요약 스크립트는 최종과 같은 것(score_vn.py, build_metrics.py, make_tables.py) + summarize_gd.py(summarize_vm.py 의 6모델 사본).
# 최종 체인을 건드리지 않는다(읽기만). 출력이 이미 있으면 각 스크립트가 거부한다.
set -u
E=/data2/deepfake/exp256; R=$E/runs/vmid256_n20; RES=$E/results; D=$RES/vmid256_n20_gd; C10=$RES/cmp10_vmid; O=$C10/n20_gd
PY=/data2/cache/pipeline/envs/frscore/bin/python; MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
CPY=/home/deepfake/miniforge3/envs/comfy/bin/python
GD="simswap blendswap uniface instantid diffswap diffface"
IDS=$(tr '\n' ',' < $R/ids_main.txt | sed 's/,$//')
LOG=$R/logs/interim_gd.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
last_mark () { grep -E "=== swap_vn (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
inflight () { local n=0 L b m c s
  for L in $R/locks/*__*__*; do [ -d "$L" ] || continue
    b=$(basename $L); m=${b%%__*}; s=${b##*__}; c=${b#*__}; c=${c%__*}
    [ -s $R/swaps/$m/$c/$s.png ] && continue
    [ "$(cat $R/locks/fails_$b 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n+1)); done; echo $n; }
jpegs () { mkdir -p $2; $PY -I -c "
import sys, os
from PIL import Image
for p in sys.argv[2:]:
    im = Image.open(p).convert('RGB'); im = im.resize((im.width * 3 // 4, im.height * 3 // 4), Image.LANCZOS)
    im.save(os.path.join(sys.argv[1], os.path.basename(p)[:-4] + '.jpg'), quality=82)
" "$2" "${@:3}"; }
log "=== 중간 보고 체인 대기 (PID $$) — out/main/DONE + GAN·Diff 스왑 종료 ==="
until [ -f $R/out/main/launcher.pid ]; do sleep 60; done
LP=$(cat $R/out/main/launcher.pid)
until [ -f $R/out/main/DONE ]; do
  if ! kill -0 "$LP" 2>/dev/null; then sleep 20; [ -f $R/out/main/DONE ] && break
    log "공격 러너(PID $LP)가 DONE 없이 종료 — 중간 보고 안 함"; exit 1; fi
  sleep 120
done
log "공격 DONE — GAN·Diff 스왑 종료 대기"
T0=$(date +%s)
until last_mark $R/logs/swap_vn_0.log && last_mark $R/logs/swap_vn_1.log && last_mark $R/logs/swap_vn_cpu.log && [ "$(inflight)" -eq 0 ]; do
  [ $(( $(date +%s) - T0 )) -gt 43200 ] && { log "GAN·Diff 스왑 12시간 넘게 미완 — 중간 보고 안 함"; exit 1; }
  sleep 120
done
log "GAN·Diff 스왑 종료 — 채점(6모델 + 보호본, CPU)"
mkdir -p $D; cd $R
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_vn.py prot $D/prot.csv >> $R/logs/gd_score_prot.log 2>&1 &
for m in $GD; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=2 $PY -I score_vn.py swap $D/swap_$m.csv $m >> $R/logs/gd_score_$m.log 2>&1 &
done
wait
for f in prot $(for m in $GD; do echo swap_$m; done); do [ -f $D/$f.csv ] || { log "채점 산출 없음: $f.csv — 중단"; exit 1; }; done
log "채점 완료 — 표"
mkdir -p $O/qwen $O/flux $O/all
cd $C10
VM_RUN=vmid256_n20_gd PYTHONNOUSERSITE=1 $PY -I build_metrics.py $IDS $O/qwen/metrics.json fs12,qmr,qmi,qnr,qni >> $LOG 2>&1 &&
VM_RUN=vmid256_n20_gd PYTHONNOUSERSITE=1 $PY -I build_metrics.py $IDS $O/flux/metrics.json fs12,fmr,fmi,fnr,fni >> $LOG 2>&1 &&
VM_RUN=vmid256_n20_gd PYTHONNOUSERSITE=1 $PY -I build_metrics.py $IDS $O/all/metrics.json fs12,qmr,qmi,qnr,qni,fmr,fmi,fnr,fni >> $LOG 2>&1 &&
$CPY make_tables.py $O/qwen "[중간 보고 · GAN·Diff 6모델만] 본실험 20장 — Qwen VAE τ.35 4칸 vs FaceShield ε12 (DiT 행은 최종 보고에)" >> $LOG 2>&1 &&
$CPY make_tables.py $O/flux "[중간 보고 · GAN·Diff 6모델만] 본실험 20장 — FLUX VAE τ.10 4칸 vs FaceShield ε12 (DiT 행은 최종 보고에)" >> $LOG 2>&1 &&
VM_RUN=vmid256_n20_gd PYTHONNOUSERSITE=1 $CPY summarize_gd.py $O/all/metrics.json $O/summary >> $LOG 2>&1 || { log "표·요약 실패"; exit 1; }
log "표·요약 완료 — 그리드(6모델 × 20장)"
CONDS="fs12:FaceShield ε12,QMR:Qwen·마스크·r50,QMI:Qwen·마스크·IRSE,QNR:Qwen·해제·r50,QNI:Qwen·해제·IRSE,FMR:FLUX·마스크·r50,FMI:FLUX·마스크·IRSE,FNR:FLUX·해제·r50,FNI:FLUX·해제·IRSE"
for m in $GD; do
  case $m in simswap|blendswap|instantid) FS="{E}/runs/a1_256gan/swaps/{model}/{cond}/{id}.png";;
             *) FS="{E}/runs/a2_256diff/swaps/{model}/{cond}/{id}.png";; esac
  $PY -I $E/tools/make_grid5.py --preset runlocal --run vmid256_n20 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
    --prot-override 'fs12={E}/prot/celeba/{cond}/{id}.png' --swap-override "fs12=$FS" \
    --ids $R/ids_main.txt --rows cond --models $m --conds "$CONDS" --out $R/grids/interim_gd --tag vm >> $R/logs/gd_grid.log 2>&1 \
    || { log "그리드 실패 $m"; exit 1; }
done
log "그리드 $(ls $R/grids/interim_gd/*.png | wc -l)장 — 메일"
jpegs x $R/grids/gd_mail $R/grids/interim_gd/grid5_simswap__img00000025_vm.png $R/grids/interim_gd/grid5_diffface__img00000025_vm.png \
  $R/grids/interim_gd/grid5_uniface__img00000025_vm.png
cat $O/summary/summary.md $O/qwen/table1_quality.md $O/qwen/table3_ism_cidr.md $O/flux/table1_quality.md $O/flux/table3_ism_cidr.md > $R/logs/gd_mail_body.txt
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] 본실험 N=20 중간 보고 — GAN·Diff 6모델만 (DiT 4모델은 최종 메일에)" $R/logs/gd_mail_body.txt \
  $O/summary/summary_cells.png $O/summary/summary_factors.png $O/qwen/table3_ism_cidr.png $O/flux/table3_ism_cidr.png $R/grids/gd_mail/*.jpg >> $R/logs/gd_mail.log 2>&1
log "=== 중간 보고 체인 종료 ==="
