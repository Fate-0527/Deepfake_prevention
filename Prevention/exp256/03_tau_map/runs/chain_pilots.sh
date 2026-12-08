#!/bin/bash
# 파일럿 체인. 본 실험은 띄우지 않는다 — 파일럿 보고 후 승인을 받아야 한다.
#   0) 1장 프로브(run_probe1.sh) 종료 대기: 완료 표식 P1_DONE 또는 그 pid 소멸 (E3)
#   1) json 에 실행 인자 기록 패치 (실행 중 공격 프로세스가 없을 때만 — E4)
#   2) 실험별: 체크리스트 → 통과 시 파일럿 → 파일럿 판정
#      체크리스트나 파일럿이 불통과면 그 실험은 거기서 멈춘다
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
L=$E/runs/chain_pilots.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $L; }

PROBE_PID=${1:-0}
log "=== 파일럿 체인 시작 — 프로브 종료 대기 (pid $PROBE_PID, 표식 P1_DONE) ==="
while ! grep -q "P1_DONE" $E/logs/s1/p1_queue.log 2>/dev/null && kill -0 $PROBE_PID 2>/dev/null; do sleep 60; done
grep -q "P1_DONE" $E/logs/s1/p1_queue.log && log "프로브 정상 종료 확인" || log "경고: 프로브가 P1_DONE 없이 사라짐 — GPU 점검은 체크리스트 E2 가 한다"

log "--- json 실행 인자 기록 패치 ---"
$PY $E/tools/patch_record_args.py 2>&1 | tee -a $L
[ ${PIPESTATUS[0]} -eq 0 ] || { log "패치 실패 — 체인 중단"; exit 1; }

for EXP in lr_low vae_shallow; do
  CFG=$E/runs/$EXP/config.json
  log "=== [$EXP] 체크리스트 (pilot) ==="
  if ! $PY $E/preflight.py $CFG pilot >> $L 2>&1; then
    log "[$EXP] 체크리스트 불통과 — 이 실험은 파일럿 진행 안 함"; continue
  fi
  log "[$EXP] 체크리스트 통과 → 파일럿 실행"
  $PY $E/run_cells.py $CFG pilot >> $L 2>&1
  log "=== [$EXP] 파일럿 판정 ==="
  if $PY $E/pilot_report.py $CFG >> $L 2>&1; then
    log "[$EXP] 파일럿 통과 — 승인 대기 (본 실험 미실행)"
  else
    log "[$EXP] 파일럿 불통과 — 본 실험 금지, 원인 확인 필요"
  fi
done
log "=== 파일럿 체인 종료 ==="
echo "CHAIN_DONE $(date)" >> $L
