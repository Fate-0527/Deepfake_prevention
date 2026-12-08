#!/bin/bash
# tau_v035_i005 전체 체인: 공격 → 스왑 → 채점/그리드
set -u
L=/data2/deepfake/exp256/runs/tau_v035_i005
PY=/data2/cache/pipeline/envs/frscore/bin/python
echo "===== 체인 시작 $(date '+%m-%d %H:%M:%S') ====="
bash $L/bw_run.sh   || { echo "[체인] 공격 실패 — 중단"; exit 1; }
bash $L/swap_run.sh || { echo "[체인] 스왑 실패 — 중단"; exit 1; }
echo "----- 채점/그리드 -----"
$PY $L/score_and_grid.py 2>&1 | grep -vE "Applied providers|model ignore|find model|set det-size|FutureWarning|tform.estimate"
echo "===== 체인 완료 $(date '+%m-%d %H:%M:%S') ====="
