#!/bin/bash
# fxlad256_n6 — 공격 DONE 뒤: DiT 스왑(Blackwell, run_cidr_cells: klein9b → klein4b → qwen2511, clean 포함) → DiT 그리드 먼저 + 중간 메일
# → GAN·Diff 작업자(swap_fl.sh 0·1·cpu) 종료 대기(로컬 GPU 를 남의 작업이 쓰는 중이면 길어질 수 있음) → 채점(score_fl, CPU) → 요약 → 전체 그리드 → 메일.
# fluxvae256_v035i005/after_fx.sh 를 고친 복사본. 출력이 이미 있으면 각 스크립트가 거부한다(덮어쓰기 없음).
set -u
E=/data2/deepfake/exp256; R=$E/runs/fxlad256_n6; CFG=$R/config.json; RES=$E/results; D=$RES/fxlad256_n6
PY=/data2/cache/pipeline/envs/frscore/bin/python
MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
MODELS="simswap blendswap uniface instantid diffswap diffface qwen2511 klein9b klein4b"
DIT="klein9b klein4b qwen2511"
CONDS="FX035:τ_vae 0.35,FX020:τ_vae 0.20,FX010:τ_vae 0.10"
LOG=$R/logs/after_fl.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
last_mark () { grep -E "=== swap_fl (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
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
  log "$m 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/$m/*/*.png 2>/dev/null | wc -l)개 (4조건 × 6장 = 24)"
done
# ── DiT 그리드 먼저 (지표 라벨 없이) ─────────────────────────────────────────
$PY -I $E/tools/make_grid5.py --preset runlocal --run fxlad256_n6 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows image --models klein9b,klein4b,qwen2511 --conds "$CONDS" --out $R/grids/dit >> $R/logs/grid.log 2>&1 \
  || { log "DiT 그리드(장 행) 실패"; exit 1; }
$PY -I $E/tools/make_grid5.py --preset runlocal --run fxlad256_n6 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows cond --models klein9b,klein4b,qwen2511 --conds "$CONDS" --out $R/grids/dit_ladder --tag ladder >> $R/logs/grid.log 2>&1 \
  || { log "DiT 그리드(τ 행) 실패"; exit 1; }
log "DiT 그리드 $(ls $R/grids/dit/*.png $R/grids/dit_ladder/*.png | wc -l)장 — 중간 메일"
jpegs x $R/grids/mail_dit $R/grids/dit/grid5_klein9b_*.png $R/grids/dit/grid5_klein4b_*.png
printf "fxlad256_n6 중간 보고 — DiT 그리드만 먼저. klein9b·klein4b × τ_vae 0.35/0.20/0.10 (행 = 6장). GAN·Diff 합성과 지표는 로컬 GPU 가 비면 이어서 나온다.\n" > $R/logs/mail_dit_body.txt
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] FLUX.2 VAE τ 사다리 6장 — klein 그리드(중간)" $R/logs/mail_dit_body.txt $R/grids/mail_dit/*.jpg >> $R/logs/mail.log 2>&1
# ── GAN·Diff 작업자 종료 대기 ───────────────────────────────────────────────
T0=$(date +%s)
until last_mark $R/logs/swap_fl_0.log && last_mark $R/logs/swap_fl_1.log && last_mark $R/logs/swap_fl_cpu.log && [ "$(inflight)" -eq 0 ]; do
  [ $(( $(date +%s) - T0 )) -gt 43200 ] && { log "GAN·Diff 스왑 12시간 넘게 미완 — 중단"; exit 1; }
  sleep 120
done
log "스왑 전부 종료 — 채점 시작"
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_fl.py test >> $R/logs/score_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_test.log | tail -1) (logs/score_test.log)"
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_fl.py prot $D/prot.csv >> $R/logs/score_prot.log 2>&1 &
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=2 $PY -I score_fl.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
wait
for f in prot $(for m in $MODELS; do echo swap_$m; done); do [ -f $D/$f.csv ] || { log "채점 산출 없음: $f.csv — 중단"; exit 1; }; done
$PY -I summarize_fl.py $RES/fxlad256_n6.md >> $LOG 2>&1 || { log "요약 실패"; exit 1; }
log "요약 완료 — 전체 그리드"
M=$(echo $MODELS | tr ' ' ',')
$PY -I $E/tools/make_grid5.py --preset runlocal --run fxlad256_n6 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows model --models $M --conds "$CONDS" --annot $R/RESULT.json --out $R/grids/all >> $R/logs/grid.log 2>&1 \
  || { log "전체 그리드 실패"; exit 1; }
log "그리드 $(ls $R/grids/*/*.png | wc -l)장 — 메일"
jpegs x $R/grids/mail_all $R/grids/all/grid5_FX010__*.png
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] FLUX.2 VAE τ 사다리 6장 × 9모델 — 지표·그리드" $RES/fxlad256_n6.md $R/grids/mail_all/*.jpg >> $R/logs/mail.log 2>&1
log "=== 후속 체인 종료 ==="
