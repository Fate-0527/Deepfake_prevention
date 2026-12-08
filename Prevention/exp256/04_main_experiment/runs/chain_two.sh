#!/bin/bash
# boundary_fine -> texmask 순차 체인 (사용자 승인: 파일럿 자동 통과 시 본 실험까지 진행)
#
# 각 실험마다: 체크리스트 -> (통과) 파일럿 -> (통과) 본 실험 -> 메일
# 하나라도 불통과면 그 실험은 거기서 멈추고, 그 사실을 메일로 알린 뒤 다음 실험으로 넘어간다.
# GPU 를 두고 겹치지 않도록 두 실험은 순차로 돈다.
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
L=$E/runs/chain_two.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }

# 0) 이미 돌고 있는 boundary_fine 파일럿이 끝날 때까지 기다린다(pid 로 판단 — E3)
W=${1:-0}
if [ "$W" -gt 0 ]; then
  log "=== 선행 파일럿(pid $W) 종료 대기 ==="
  while kill -0 "$W" 2>/dev/null; do sleep 60; done
fi

run_experiment () {       # run_experiment <이름> <파일럿이미_실행됨?>
  local NAME=$1 PILOT_DONE=${2:-no}
  local CFG=$E/runs/$NAME/config.json
  local OUT=$($PY -c "import json;print(json.load(open('$CFG'))['out_root'])")

  if [ "$PILOT_DONE" = "no" ]; then
    log "=== [$NAME] 체크리스트 (pilot) ==="
    if ! $PY $E/preflight.py "$CFG" pilot >> "$L" 2>&1; then
      log "[$NAME] 체크리스트 불통과 — 중단"
      { echo "[$NAME] 파일럿 체크리스트 불통과. 본 실험 미실행."; echo;
        tail -40 "$L"; } | $PY $E/tools/notify_mail.py "[중단] exp256 $NAME 체크리스트" - >> "$L" 2>&1
      return 1
    fi
    log "[$NAME] 체크리스트 통과 -> 파일럿 실행"
    $PY $E/run_cells.py "$CFG" pilot >> "$L" 2>&1
  else
    log "=== [$NAME] 파일럿은 이미 실행됨 — 판정만 수행 ==="
  fi

  log "=== [$NAME] 파일럿 판정 ==="
  if ! $PY $E/pilot_report.py "$CFG" >> "$L" 2>&1; then
    log "[$NAME] 파일럿 불통과 — 본 실험 금지"
    { echo "[$NAME] 파일럿 불통과. 본 실험을 실행하지 않았습니다."; echo;
      sed -n '/| 기준/,$p' $(ls -t $E/runs/$NAME/pilot_report_*.md | head -1);
    } | $PY $E/tools/notify_mail.py "[중단] exp256 $NAME 파일럿 불통과" - >> "$L" 2>&1
    return 1
  fi
  log "[$NAME] 파일럿 통과 -> 본 실험 체크리스트"

  if ! $PY $E/preflight.py "$CFG" main >> "$L" 2>&1; then
    log "[$NAME] 본 실험 체크리스트 불통과 — 중단"
    { echo "[$NAME] 본 실험 체크리스트 불통과."; echo; tail -40 "$L"; } \
      | $PY $E/tools/notify_mail.py "[중단] exp256 $NAME 본 체크리스트" - >> "$L" 2>&1
    return 1
  fi

  log "[$NAME] 본 실험 시작 (감시자 + 메일 알림)"
  setsid nohup bash $E/tools/watch_and_mail.sh "$CFG" main "[exp256] $NAME 본 실험 완료" \
      > /dev/null 2>&1 < /dev/null &
  disown
  bash $E/supervise.sh "$CFG" main >> "$L" 2>&1
  if [ -f "$OUT/main/DONE" ]; then
    log "[$NAME] 본 실험 완료 ($(cat "$OUT/main/DONE"))"
  else
    log "[$NAME] 본 실험이 DONE 없이 종료 — watch_and_mail 이 알림"
  fi
}

log "=========== 두 실험 체인 시작 ==========="
run_experiment boundary_fine yes      # 파일럿은 이미 실행됨, 판정부터
log "--- boundary_fine 단계 종료 ---"
run_experiment texmask no
log "=========== 두 실험 체인 종료 ==========="
{ echo "두 실험 체인이 끝났습니다."; echo;
  echo "--- boundary_fine ---"; tail -5 $E/runs/boundary_fine/out/main/run.log 2>/dev/null;
  echo; echo "--- texmask ---";  tail -5 $E/runs/texmask/out/main/run.log 2>/dev/null;
} | $PY $E/tools/notify_mail.py "[exp256] 두 실험 체인 전체 종료" - >> "$L" 2>&1
echo "CHAIN_TWO_DONE $(date)" >> "$L"
