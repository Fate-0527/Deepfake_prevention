#!/bin/bash
# 공격 완료 대기 → 스왑 → 채점·그리드. bw_run.sh 가 끝난 뒤 이어서 돈다.
set -u
L=/data2/deepfake/exp256/runs/tau_id_070
while pgrep -f "tau_id_070/bw[_]run.sh" >/dev/null; do sleep 120; done
echo "[체인] 공격 종료 확인 $(date '+%m-%d %H:%M')  칸 $(ls -d $L/out/main/*/ 2>/dev/null|wc -l)/7"
bash $L/swap_run.sh
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" /home/deepfake/miniforge3/envs/instantid/bin/python \
  $L/score_and_grid.py > $L/score.log 2>&1
echo "[체인] 전체 완료 $(date '+%m-%d %H:%M')"
