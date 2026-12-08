#!/bin/bash
# decoy256_p1 — 공격 DONE 뒤: DiT 스왑(Blackwell, klein9b → qwen2511, clean 포함) → GAN·Diff 작업자(swap_dc.sh 0·1·cpu) 종료 대기
# → 채점(score_dc + score_decoy_sim, CPU) → 요약(summarize_dc: ①~⑤) → 5열 그리드 → 메일.  fluxvae256_v035i005/after_fx.sh 를 고친 복사본.
set -u
E=/data2/deepfake/exp256; R=$E/runs/decoy256_p1; CFG=$R/config.json; RES=$E/results; D=$RES/decoy256_p1
PY=/data2/cache/pipeline/envs/frscore/bin/python; MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
MODELS="simswap blendswap uniface instantid diffswap diffface qwen2511 klein9b"
CONDS="D030:디코이 cos≥0.30,D050:디코이 cos≥0.50,D070:디코이 cos≥0.70,U005:무목표 cos≤0.05"
LOG=$R/logs/after_dc.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
last_mark () { grep -E "=== swap_dc (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
inflight () { local n=0 L b m c s
  for L in $R/locks/*__*__*; do [ -d "$L" ] || continue
    b=$(basename $L); m=${b%%__*}; s=${b##*__}; c=${b#*__}; c=${c%__*}
    [ -s $R/swaps/$m/$c/$s.png ] && continue
    [ "$(cat $R/locks/fails_$b 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n+1)); done; echo $n; }
bw_busy () { ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST 'nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l' </dev/null 2>/dev/null; }
log "=== 후속 체인 대기 (PID $$) — out/main/DONE ==="
LP=$(cat $R/out/main/launcher.pid)
until [ -f $R/out/main/DONE ]; do
  if ! kill -0 "$LP" 2>/dev/null; then sleep 20; [ -f $R/out/main/DONE ] && break
    log "공격 러너(PID $LP)가 DONE 없이 종료 — 멈춤 (out/main/run.log 확인)"; exit 1; fi
  sleep 60
done
log "공격 DONE"
for m in klein9b qwen2511; do
  until [ "$(bw_busy)" = "0" ]; do log "Blackwell 사용 중 — 5분 뒤 재확인"; sleep 300; done
  t0=$(date +%s)
  PYTHONNOUSERSITE=1 $PY $E/run_cidr_cells.py $CFG main $m >> $LOG 2>&1
  log "$m 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/$m/*/*.png 2>/dev/null | wc -l)개 (5조건 × 1장 = 5)"
done
T0=$(date +%s)
until last_mark $R/logs/swap_dc_0.log && last_mark $R/logs/swap_dc_1.log && last_mark $R/logs/swap_dc_cpu.log && [ "$(inflight)" -eq 0 ]; do
  [ $(( $(date +%s) - T0 )) -gt 43200 ] && { log "GAN·Diff 스왑 12시간 넘게 미완 — 중단"; exit 1; }
  sleep 120
done
log "스왑 전부 종료 — 채점 시작"
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_dc.py test >> $R/logs/score_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_test.log | tail -1) (logs/score_test.log)"
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_dc.py prot $D/prot.csv >> $R/logs/score_prot.log 2>&1 &
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=2 $PY -I score_dc.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 $PY -I score_decoy_sim.py $D/decoy_sim.csv >> $R/logs/score_decoy.log 2>&1 &
wait
for f in prot decoy_sim $(for m in $MODELS; do echo swap_$m; done); do [ -f $D/$f.csv ] || { log "채점 산출 없음: $f.csv — 중단"; exit 1; }; done
$PY -I summarize_dc.py $RES/decoy256_p1.md >> $LOG 2>&1 || { log "요약 실패"; exit 1; }
log "요약 완료 — 그리드(5열 정본)"
M=$(echo $MODELS | tr ' ' ',')
$PY -I $E/tools/make_grid5.py --preset runlocal --run decoy256_p1 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows model --models $M --conds "$CONDS" --annot $R/RESULT.json --out $R/grids >> $R/logs/grid.log 2>&1 || { log "그리드(모델 행) 실패"; exit 1; }
$PY -I $E/tools/make_grid5.py --preset runlocal --run decoy256_p1 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows cond --models $M --conds "$CONDS" --annot $R/RESULT.json --out $R/grids/by_model --tag dc >> $R/logs/grid.log 2>&1 || { log "그리드(모델별) 실패"; exit 1; }
log "그리드 $(ls $R/grids/*.png $R/grids/by_model/*.png 2>/dev/null | wc -l)장 — 메일"
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] 디코이 표적 신원 항 1장 파일럿 — 지표·그리드" $RES/decoy256_p1.md \
  $R/grids/grid5_D050__img00000025.png $R/grids/grid5_D070__img00000025.png >> $R/logs/mail.log 2>&1
log "=== 후속 체인 종료 ==="
