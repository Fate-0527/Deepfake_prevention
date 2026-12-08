#!/bin/bash
# irs256_p1 — 공격 DONE 뒤: DiT 스왑(Blackwell, run_cidr_cells: klein9b → klein4b → qwen2511 → qwen2509; clean 은 사본이라 건너뜀)
# → GAN·Diff 작업자(swap_irs.sh 0·1·cpu) 종료 대기 → 채점(score_irs, CPU) → 표(cmp9_irse/p1: FS12 · r50 T5·−.20·−.50 · IRSE 2칸, 1장 10모델)
# → FS12 대비 승패 요약(summarize_irs.py) → 그리드(모델마다 행 = 방법) → 메일.
# odeep256_p1/after_od.sh 복사본. 출력이 이미 있으면 각 스크립트가 거부한다(덮어쓰기 없음).
set -u
E=/data2/deepfake/exp256; R=$E/runs/irs256_p1; CFG=$R/config.json; RES=$E/results; D=$RES/irs256_p1; C8=$RES/cmp9_irse
PY=/data2/cache/pipeline/envs/frscore/bin/python; MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
CPY=/home/deepfake/miniforge3/envs/comfy/bin/python
MODELS="simswap blendswap uniface instantid diffswap diffface qwen2509 qwen2511 klein4b klein9b"
DIT="klein9b klein4b qwen2511 qwen2509"
LOG=$R/logs/after_irs.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
last_mark () { grep -E "=== swap_irs (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
inflight () { local n=0 L b m c s
  for L in $R/locks/*__*__*; do [ -d "$L" ] || continue
    b=$(basename $L); m=${b%%__*}; s=${b##*__}; c=${b#*__}; c=${c%__*}
    [ -s $R/swaps/$m/$c/$s.png ] && continue
    [ "$(cat $R/locks/fails_$b 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n+1)); done; echo $n; }
bw_busy () { ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST 'nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l' </dev/null 2>/dev/null; }
jpegs () { mkdir -p $1; $PY -I -c "
import sys, os
from PIL import Image
for p in sys.argv[2:]:
    im = Image.open(p).convert('RGB'); im = im.resize((im.width * 3 // 4, im.height * 3 // 4), Image.LANCZOS)
    im.save(os.path.join(sys.argv[1], os.path.basename(p)[:-4] + '.jpg'), quality=82)
" "$1" "${@:2}"; }
log "=== 후속 체인 대기 (PID $$) — out/main/DONE ==="
until [ -f $R/out/main/launcher.pid ]; do sleep 60; done
LP=$(cat $R/out/main/launcher.pid)
until [ -f $R/out/main/DONE ]; do
  if ! kill -0 "$LP" 2>/dev/null; then sleep 20; [ -f $R/out/main/DONE ] && break
    log "공격 러너(PID $LP)가 DONE 없이 종료 — 멈춤 (out/main/run.log 확인)"; exit 1; fi
  sleep 60
done
log "공격 DONE"
for m in $DIT; do
  until [ "$(bw_busy)" = "0" ]; do log "Blackwell 사용 중 — 5분 뒤 재확인"; sleep 300; done
  t0=$(date +%s)
  PYTHONNOUSERSITE=1 $PY $E/run_cidr_cells.py $CFG main $m >> $LOG 2>&1
  log "$m 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/$m/*/*.png 2>/dev/null | wc -l)개 (clean 사본 1 + 2칸 × 1장 = 3)"
done
log "DiT 끝"
T0=$(date +%s)
until last_mark $R/logs/swap_irs_0.log && last_mark $R/logs/swap_irs_1.log && last_mark $R/logs/swap_irs_cpu.log && [ "$(inflight)" -eq 0 ]; do
  [ $(( $(date +%s) - T0 )) -gt 43200 ] && { log "GAN·Diff 스왑 12시간 넘게 미완 — 중단"; exit 1; }
  sleep 120
done
log "GAN·Diff 스왑 종료 — 채점"
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_irs.py test >> $R/logs/score_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_test.log | tail -1) (logs/score_test.log)"
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_irs.py prot $D/prot.csv >> $R/logs/score_prot.log 2>&1 &
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=2 $PY -I score_irs.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
wait
for f in prot $(for m in $MODELS; do echo swap_$m; done); do [ -f $D/$f.csv ] || { log "채점 산출 없음: $f.csv — 중단"; exit 1; }; done
mkdir -p $C8/p1
PYTHONNOUSERSITE=1 $PY -I $C8/build_metrics.py img00000025 $C8/p1/metrics.json fs12,t5,od1,od2,irs1,irs2 >> $LOG 2>&1
( cd $C8 && $CPY make_tables.py $C8/p1 "검증 1장(img00000025) — FaceShield ε12 · CW r50 · CW IRSE-101(FaceShield 인코더)" ) >> $LOG 2>&1 || { log "표 실패"; exit 1; }
PYTHONNOUSERSITE=1 $PY -I $R/summarize_irs.py $C8/p1/metrics.json $C8/p1/vs_fs12.md >> $LOG 2>&1 || { log "요약 실패"; exit 1; }
log "표·요약 완료 — 그리드"
CONDS="fs12:FaceShield ε12,V035_I005:r50 τ .35/.05 (T5),V035_IM050:r50 τ .35/−.50,IRS_IM015:IRSE τ .35/−.15,IRS_IM030:IRSE τ .35/−.30"
for m in $MODELS; do
  case $m in simswap|blendswap|instantid) FS="{E}/runs/a1_256gan/swaps/{model}/{cond}/{id}.png";;
             uniface|diffswap|diffface) FS="{E}/runs/a2_256diff/swaps/{model}/{cond}/{id}.png";;
             *) FS="{E}/swaps/celeba/{cond}/{model}/{id}.png";; esac
  case $m in qwen2509|klein4b) T5S="{E}/runs/t5fill256/swaps/{model}/{cond}/{id}.png";; *) T5S="{E}/runs/t5_v035i005/swaps/{model}/{cond}/{id}.png";; esac
  $PY -I $E/tools/make_grid5.py --preset runlocal --run irs256_p1 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
    --prot-override 'fs12={E}/prot/celeba/{cond}/{id}.png' --swap-override "fs12=$FS" \
    --prot-override 'V035_I005={E}/runs/t5_v035i005/out/main/{cond}/{id}.png' --swap-override "V035_I005=$T5S" \
    --prot-override 'V035_IM050={E}/runs/odeep256_p1/out/main/{cond}/{id}.png' --swap-override 'V035_IM050={E}/runs/odeep256_p1/swaps/{model}/{cond}/{id}.png' \
    --ids $R/ids_main.txt --rows cond --models $m --conds "$CONDS" --out $R/grids/by_model --tag od >> $R/logs/grid.log 2>&1 \
    || { log "그리드 실패 $m"; exit 1; }
done
log "그리드 $(ls $R/grids/by_model/*.png | wc -l)장 — 메일"
jpegs $R/grids/mail $R/grids/by_model/*.png
cat $C8/p1/vs_fs12.md $C8/p1/table1_quality.md $C8/p1/table3_ism_cidr.md $C8/p1/table4_arc_vgg.md $C8/p1/table2_psnr_ssim.md > $R/logs/mail_body.txt
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] CW 신원 항 = FaceShield 인코더(IRSE-101) τ_id −.15·−.30 1장 × 10모델 — FaceShield ε12 대비" $R/logs/mail_body.txt $C8/p1/table3_ism_cidr.png $C8/p1/table1_quality.png $R/grids/mail/*.jpg >> $R/logs/mail.log 2>&1
log "=== 후속 체인 종료 ==="
