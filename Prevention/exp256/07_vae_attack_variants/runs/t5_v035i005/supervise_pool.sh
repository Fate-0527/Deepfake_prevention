#!/bin/bash
# t5_v035i005 감시자 (tau_lo256/supervise_pool.sh 그대로 복사) — exp256/supervise.sh 복사본. run_cells.py 대신 run_pool.py 를 띄운다.
# 사용: supervise_pool.sh <config.json> main
# DONE 전에 죽으면 다시 띄운다(재개는 칸·이미지 단위 자동, 재시작 6회 상한).
# 원본과 다른 점: 원격 준비 실패·동등성 불통과는 재시작해도 같은 결과라 재시작하지 않고 멈춘다.
set -u
CFG=$1; MODE=$2
E=/data2/deepfake/exp256
OUT=$(python3 -c "import json;print(json.load(open('$CFG'))['out_root'])")/$MODE
mkdir -p "$OUT"
LOG=$OUT/supervisor.log
log () { echo "[$(date '+%m-%d %H:%M:%S')][sup] $*" >> "$LOG"; }

log "=== 감시자 시작 (PID $$) cfg=$CFG mode=$MODE ==="
N=0
while [ ! -f "$OUT/DONE" ]; do
  N=$((N+1))
  if [ "$N" -gt 6 ]; then log "재시작 6회 초과 — 중단. 원인 확인 필요"; exit 1; fi
  log "run_pool.py 실행 #$N"
  PYTHONNOUSERSITE=1 /data2/cache/pipeline/envs/frscore/bin/python $E/run_pool.py "$CFG" "$MODE" >> "$OUT/run_stdout.log" 2>&1
  RC=$?
  [ -f "$OUT/DONE" ] && break
  if grep -qE "원격 준비 실패|동등성.*불통과|동등성 검증 실행 실패|동등성 기준\(파일럿 출력\) 없음" "$OUT/run.log" 2>/dev/null; then
    log "run_pool.py 종료 rc=$RC — 원격 준비/동등성 실패 기록이 있어 재시작하지 않는다. run.log 확인 필요"; exit 2
  fi
  log "run_pool.py 종료 rc=$RC, DONE 없음 — 60초 후 재시작"
  sleep 60
done
log "=== DONE 확인, 감시자 종료 ==="
