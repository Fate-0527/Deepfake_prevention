#!/bin/bash
# fxid256_n6 — 공격 DONE 뒤: DiT 스왑(Blackwell, run_cidr_cells: klein9b → klein4b → qwen2511; clean 은 fxlad 사본이라 건너뜀)
# → GAN·Diff 작업자(swap_fi.sh 0·1·cpu) 종료 대기 → 채점(score_fi, CPU) → 표(cmp6_fluxid/fi_all: FaceShield ε12 · FV010 · FX010 · FI020 · FI040, 6장 9모델)
# → 그리드(장마다 행 = τ_id 사다리, 모델마다) → 메일.
# fxlad256_n6/after_fl.sh 를 고친 복사본. 출력이 이미 있으면 각 스크립트가 거부한다(덮어쓰기 없음).
set -u
E=/data2/deepfake/exp256; R=$E/runs/fxid256_n6; CFG=$R/config.json; RES=$E/results; D=$RES/fxid256_n6; C6=$RES/cmp6_fluxid
PY=/data2/cache/pipeline/envs/frscore/bin/python; MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
CPY=/home/deepfake/miniforge3/envs/comfy/bin/python
MODELS="simswap blendswap uniface instantid diffswap diffface qwen2511 klein9b klein4b"
DIT="klein9b klein4b qwen2511"
LOG=$R/logs/after_fi.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
last_mark () { grep -E "=== swap_fi (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
inflight () { local n=0 L b m c s
  for L in $R/locks/*__*__*; do [ -d "$L" ] || continue
    b=$(basename $L); m=${b%%__*}; s=${b##*__}; c=${b#*__}; c=${c%__*}
    [ -s $R/swaps/$m/$c/$s.png ] && continue
    [ "$(cat $R/locks/fails_$b 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n+1)); done; echo $n; }
bw_busy () { ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST 'nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l' </dev/null 2>/dev/null; }
jpegs () { mkdir -p $2; $PY -I -c "
import sys, os
from PIL import Image
for p in sys.argv[2:]:
    im = Image.open(p).convert('RGB'); im = im.resize((im.width * 3 // 4, im.height * 3 // 4), Image.LANCZOS)
    im.save(os.path.join(sys.argv[1], os.path.basename(p)[:-4] + '.jpg'), quality=82)
" "$2" "${@:3}"; }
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
  log "$m 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/$m/*/*.png 2>/dev/null | wc -l)개 (clean 사본 6 + 2조건 × 6장 = 18)"
done
log "DiT 끝"
T0=$(date +%s)
until last_mark $R/logs/swap_fi_0.log && last_mark $R/logs/swap_fi_1.log && last_mark $R/logs/swap_fi_cpu.log && [ "$(inflight)" -eq 0 ]; do
  [ $(( $(date +%s) - T0 )) -gt 43200 ] && { log "GAN·Diff 스왑 12시간 넘게 미완 — 중단"; exit 1; }
  sleep 120
done
log "GAN·Diff 스왑 종료 — 채점"
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_fi.py test >> $R/logs/score_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_test.log | tail -1) (logs/score_test.log)"
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_fi.py prot $D/prot.csv >> $R/logs/score_prot.log 2>&1 &
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=2 $PY -I score_fi.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
wait
for f in prot $(for m in $MODELS; do echo swap_$m; done); do [ -f $D/$f.csv ] || { log "채점 산출 없음: $f.csv — 중단"; exit 1; }; done
mkdir -p $C6/fi_all
PYTHONNOUSERSITE=1 $PY -I $C6/build_metrics.py $(tr '\n' ',' < $R/ids_main.txt | sed 's/,$//') $C6/fi_all/metrics.json fs12,fv010,fx010,fi020,fi040 >> $LOG 2>&1
( cd $C6 && $CPY make_tables.py $C6/fi_all "검증 6장 — FaceShield ε12 · FLUX 단독 · FLUX+r50 τ_id .05/−.20/−.40" ) >> $LOG 2>&1 || { log "표 실패"; exit 1; }
log "표 완료 — 그리드"
CONDS="FV010:신원 항 끔,FX010:τ_id 0.05,FI020:τ_id −0.20,FI040:τ_id −0.40"
$PY -I $E/tools/make_grid5.py --preset runlocal --run fxid256_n6 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --prot-override 'FV010={E}/runs/fxvo256_n6/out/main/{cond}/{id}.png' --swap-override 'FV010={E}/runs/fxvo256_n6/swaps/{model}/{cond}/{id}.png' \
  --prot-override 'FX010={E}/runs/fxlad256_n6/out/main/{cond}/{id}.png' --swap-override 'FX010={E}/runs/fxlad256_n6/swaps/{model}/{cond}/{id}.png' \
  --ids $R/ids_main.txt --rows cond --models simswap,uniface,diffface,instantid,blendswap,klein9b,qwen2511 --conds "$CONDS" \
  --out $R/grids/ladder --tag idlad >> $R/logs/grid.log 2>&1 || { log "그리드(사다리) 실패"; exit 1; }
$PY -I $E/tools/make_grid5.py --preset runlocal --run fxid256_n6 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows model --models $(echo $MODELS | tr ' ' ',') --conds "FI040:τ_id −0.40" --out $R/grids/all >> $R/logs/grid.log 2>&1 \
  || { log "그리드(모델 행) 실패"; exit 1; }
log "그리드 $(ls $R/grids/*/*.png | wc -l)장 — 메일"
jpegs x $R/grids/mail $R/grids/ladder/grid5_simswap__img00000025_idlad.png $R/grids/ladder/grid5_uniface__img00000025_idlad.png $R/grids/ladder/grid5_diffface__img00000025_idlad.png
cat $C6/fi_all/table3_ism_cidr.md $C6/fi_all/table4_arc_vgg.md $C6/fi_all/table2_psnr_ssim.md $C6/fi_all/table1_quality.md > $R/logs/mail_body.txt
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] FLUX VAE τ.10 + r50 τ_id 사다리(.05/−.20/−.40) 6장 × 9모델 — FaceShield ε12 대비" $R/logs/mail_body.txt $C6/fi_all/table3_ism_cidr.png $C6/fi_all/table1_quality.png $R/grids/mail/*.jpg >> $R/logs/mail.log 2>&1
log "=== 후속 체인 종료 ==="
