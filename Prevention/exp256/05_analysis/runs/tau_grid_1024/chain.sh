#!/bin/bash
# J/H(tau_id_1024) 가 끝나면 12칸 격자의 남은 6칸을 이어서 돌린다.
# 대기는 PID 로 건다 — pgrep 패턴은 자기 명령문을 잡는다(2026-11-06 에 세 번 당함).
set -u
cd /data2/deepfake/exp256
echo "[chain] tau_id_1024(PID 2682834) 종료 대기 $(date)"
while kill -0 2682834 2>/dev/null; do sleep 120; done
echo "[chain] 종료 확인 $(date)"
echo "[chain] tau_id_1024 결과:"
for c in J_V20I15 H_V65I15; do echo "  $c $(ls runs/tau_id_1024/out/main/$c/*.png 2>/dev/null|wc -l)/4"; done
P=/home/deepfake/miniforge3/envs/instantid/bin/python
$P preflight.py runs/tau_grid_1024/config.json main 2>&1 | tail -3
if ! $P preflight.py runs/tau_grid_1024/config.json main 2>&1 | grep -q "판정: 통과"; then
  echo "[chain] preflight 불통과 — 중단"; exit 1
fi
echo "[chain] 격자 6칸 시작 $(date)"
exec $P run_cells.py runs/tau_grid_1024/config.json main
