#!/bin/bash
# 본 실험 감시자.  사용: supervise.sh <config.json> <mode>
# run_cells.py 가 DONE 표식을 남기기 전에 죽으면 다시 띄운다(재개는 칸·이미지 단위 자동).
# 대기는 pgrep 이 아니라 자식 pid 와 DONE 파일로만 판단한다 (E3).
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
  log "run_cells.py 실행 #$N"
  /data2/cache/pipeline/envs/frscore/bin/python $E/run_cells.py "$CFG" "$MODE" >> "$OUT/run_stdout.log" 2>&1
  RC=$?
  [ -f "$OUT/DONE" ] && break
  log "run_cells.py 종료 rc=$RC, DONE 없음 — 60초 후 재시작"
  sleep 60
done
log "=== DONE 확인, 감시자 종료 ==="
