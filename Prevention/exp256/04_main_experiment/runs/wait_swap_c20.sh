#!/bin/bash
# Blackwell 이 비면 confirm20 보호본을 나머지 DiT 3종으로 스왑한다 (klein9b 는 완료).
# 남의 작업과 연산을 나눠 쓰지 않는다 (2026-10-31 결정). 10분 간격 확인.
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
CFG=$E/runs/confirm20/config.json
L=$E/runs/wait_swap_c20.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
log "=== 대기 시작: Blackwell 이 빌 때까지 ==="
while true; do
  n=$(timeout 60 ssh -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST \
      "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l" 2>/dev/null)
  if [ -z "$n" ]; then log "원격 확인 실패 — 재시도"
  elif [ "$n" -eq 0 ]; then
    log "Blackwell 비었음 — 스왑 시작"
    for m in qwen2511 qwen2509 klein4b; do
      log "[$m] 시작"
      $PY $E/run_cidr_cells.py "$CFG" main "$m" >> "$L" 2>&1 && log "[$m] 완료" || log "[$m] 일부 실패"
    done
    { echo "confirm20 보호본의 DiT 3종(qwen2511/qwen2509/klein4b) 스왑이 끝났습니다."
      echo "klein9b 는 10-31 에 완료. 이제 score_swap.py 로 4종 전체를 채점할 수 있습니다."
      echo; tail -20 "$L"; } | $PY $E/tools/notify_mail.py "[exp256] confirm20 DiT 3종 스왑 완료" - >> "$L" 2>&1
    log "=== 전체 종료 ==="; exit 0
  fi
  sleep 600
done
