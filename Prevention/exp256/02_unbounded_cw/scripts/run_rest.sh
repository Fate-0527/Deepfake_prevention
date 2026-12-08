#!/bin/bash
# τ 확장이 끝나면(로그 마커로 판정) 항 절제를 돌리고, 마지막에 전체 요약을 쓴다.
# pgrep 대신 로그 마커를 보므로 모니터링 명령어에 영향받지 않는다.
E=/data2/deepfake/exp256
while ! grep -q "TAU_PUSH_DONE" "$E/logs/tau_push.log" 2>/dev/null; do sleep 180; done
echo "=== τ 확장 완료 확인, 항 절제 시작 $(date) ==="
bash "$E/run_ablate_terms.sh"
echo "=== 전체 요약 생성 $(date) ==="
/data2/cache/pipeline/envs/frscore/bin/python "$E/summarize_all.py" 2>&1 | grep -viE "warning|download"
echo "ALL_DONE $(date)"
