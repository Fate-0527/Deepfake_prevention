#!/bin/bash
# confirm20 보호본을 나머지 DiT 3종으로 스왑. khs 작업과 GPU 공유 (2026-11-02 사용자 지시).
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
CFG=$E/runs/confirm20/config.json
L=$E/runs/wait_swap_c20.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
log "=== khs 와 공유하며 즉시 시작 ==="
for m in qwen2511 qwen2509 klein4b; do
  log "[$m] 시작"
  $PY $E/run_cidr_cells.py "$CFG" main "$m" >> "$L" 2>&1 && log "[$m] 완료" || log "[$m] 일부 실패"
done
{ echo "confirm20 보호본의 DiT 3종(qwen2511/qwen2509/klein4b) 스왑이 끝났습니다."
  echo "klein9b 는 10-31 완료. 이제 4종 전체로 score_swap.py 를 돌릴 수 있습니다."
  echo; tail -25 "$L"; } | $PY $E/tools/notify_mail.py "[exp256] confirm20 DiT 3종 스왑 완료" - >> "$L" 2>&1
log "=== 전체 종료 ==="
