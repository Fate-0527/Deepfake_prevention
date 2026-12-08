#!/bin/bash
# Blackwell 이 비면(남의 연산 작업 없음) bw_assist.py 를 붙인다.
# PID 하나만 보지 않는다: khs 가 곧바로 다음 작업을 띄우면 계속 기다린다.
# 로컬 본 실험이 먼저 끝나면(DONE) 붙이지 않고 종료한다.
set -u
CFG=$1
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
OUT=$($PY -c "import json;print(json.load(open('$CFG'))['out_root'])")/main
L=$(dirname "$CFG")/bw_assist.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
log "=== 대기 시작: Blackwell 이 빌 때까지 10분 간격 확인 ==="
while true; do
  if [ -f "$OUT/DONE" ]; then log "로컬 본 실험이 먼저 끝남 — 보조 없이 종료"; exit 0; fi
  apps=$(timeout 60 ssh -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST \
         "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l" 2>/dev/null)
  if [ -z "$apps" ]; then
    log "원격 확인 실패(접속) — 다음 주기에 재시도"
  elif [ "$apps" -eq 0 ]; then
    log "Blackwell 비었음 — 보조 시작"
    echo "Blackwell GPU 가 비어 confirm20 보조 워커를 붙였습니다. 동등성 파일럿부터 진행합니다. 로그: $L" \
      | $PY $E/tools/notify_mail.py "[exp256] Blackwell 보조 시작" - >> "$L" 2>&1
    $PY $E/tools/bw_assist.py "$CFG" >> "$L" 2>&1
    rc=$?
    log "보조 종료 rc=$rc"
    { echo "confirm20 Blackwell 보조가 끝났습니다 (rc=$rc)."; echo; tail -25 "$L"; } \
      | $PY $E/tools/notify_mail.py "[exp256] Blackwell 보조 종료 rc=$rc" - >> "$L" 2>&1
    exit $rc
  fi
  sleep 600
done
