#!/bin/bash
# 선행 R75 파이프라인(pid 인자)이 끝나면 τ_id 스윕을 시작한다.
# pgrep 패턴 대신 pid 를 직접 기다리므로 모니터링 명령어에 오염되지 않는다.
E=/data2/deepfake/exp256
W=${1:-0}
while [ "$W" -gt 0 ] && kill -0 "$W" 2>/dev/null; do sleep 120; done
echo "=== 선행 작업(pid $W) 종료 확인 $(date) — τ_id 스윕 시작 ==="
bash $E/run_tauid.sh
