#!/bin/bash
# nomask256_v035i005 — 공격 DONE 뒤: DiT 스왑(Blackwell, run_cidr_cells: klein9b → qwen2511, clean 포함) →
# GAN·Diff 스왑 작업자(swap_nm.sh 0·1·cpu) 종료 대기 → 채점(score_nm, CPU) → 요약(summarize_nm) → 5열 그리드(tools/make_grid5.py) → 메일.
# t5_v035i005 의 dit_after_t5.sh + final_t5.sh 를 1장에 맞춰 합친 복사본. 출력이 이미 있으면 각 스크립트가 거부한다(덮어쓰기 없음).
set -u
E=/data2/deepfake/exp256; R=$E/runs/nomask256_v035i005; CFG=$R/config.json; RES=$E/results; D=$RES/nomask256_v035i005
PY=/data2/cache/pipeline/envs/frscore/bin/python
MODELS="simswap blendswap uniface instantid diffswap diffface qwen2511 klein9b"
LOG=$R/logs/after_nm.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
last_mark () { grep -E "=== swap_nm (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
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
log "공격 DONE — $(grep 동등성 $R/out/main/run.log | tail -1 | cut -c17-)"
# ── DiT 스왑: Blackwell 에 연산 프로세스가 하나도 없을 때만 시작 ─────────────
for m in klein9b qwen2511; do
  until [ "$(bw_busy)" = "0" ]; do log "Blackwell 사용 중 — 5분 뒤 재확인"; sleep 300; done
  t0=$(date +%s)
  PYTHONNOUSERSITE=1 $PY $E/run_cidr_cells.py $CFG main $m >> $LOG 2>&1
  log "$m 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/$m/*/*.png 2>/dev/null | wc -l)개 (3조건 × 1장 = 3)"
done
# ── GAN·Diff 작업자 종료 대기 ───────────────────────────────────────────────
T0=$(date +%s)
until last_mark $R/logs/swap_nm_0.log && last_mark $R/logs/swap_nm_1.log && last_mark $R/logs/swap_nm_cpu.log && [ "$(inflight)" -eq 0 ]; do
  [ $(( $(date +%s) - T0 )) -gt 21600 ] && { log "GAN·Diff 스왑 6시간 넘게 미완 — 중단"; exit 1; }
  sleep 60
done
log "스왑 전부 종료 — 채점 시작"
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_nm.py test >> $R/logs/score_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_test.log | tail -1) (logs/score_test.log)"
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_nm.py prot $D/prot.csv >> $R/logs/score_prot.log 2>&1 &
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=2 $PY -I score_nm.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
wait
for f in prot $(for m in $MODELS; do echo swap_$m; done); do [ -f $D/$f.csv ] || { log "채점 산출 없음: $f.csv — 중단"; exit 1; }; done
$PY -I summarize_nm.py $RES/nomask256_v035i005.md >> $LOG 2>&1 || { log "요약 실패"; exit 1; }
log "요약 완료 — 그리드(5열 정본)"
M=$(echo $MODELS | tr ' ' ',')
$PY -I $E/tools/make_grid5.py --preset runlocal --run nomask256_v035i005 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows model --models $M --conds "N_V035_I005:마스크 해제 τ 0.35/0.05,M_V035_I005:마스크 τ 0.35/0.05 (대조)" \
  --annot $R/RESULT.json --out $R/grids >> $R/logs/grid.log 2>&1 || { log "그리드(모델 행) 실패"; exit 1; }
$PY -I $E/tools/make_grid5.py --preset runlocal --run nomask256_v035i005 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows cond --models $M --conds "M_V035_I005:마스크 τ 0.35/0.05 (대조),N_V035_I005:마스크 해제 τ 0.35/0.05" \
  --annot $R/RESULT.json --out $R/grids/by_model --tag nm >> $R/logs/grid.log 2>&1 || { log "그리드(모델별) 실패"; exit 1; }
log "그리드 $(ls $R/grids/*.png $R/grids/by_model/*.png 2>/dev/null | wc -l)장 — 메일"
PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/instantid/bin/python $E/tools/notify_mail_attach.py \
  "[exp256] 마스크 해제 1장 파일럿 τ 0.35/0.05 — 그리드" $RES/nomask256_v035i005.md $R/grids/grid5_N_V035_I005__img00000025.png $R/grids/grid5_M_V035_I005__img00000025.png >> $R/logs/mail.log 2>&1
log "=== 후속 체인 종료 ==="
