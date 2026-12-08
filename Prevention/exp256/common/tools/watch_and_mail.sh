#!/bin/bash
# 실험이 끝나면(= DONE 표식 생성) 결과 요약을 메일로 보낸다.
#   사용: watch_and_mail.sh <config.json> <mode> <제목>
# 대기는 DONE 파일로만 판단한다(E3). 자격증명이 없으면 메일만 건너뛰고 요약은 로그에 남긴다.
set -u
CFG=$1; MODE=$2; SUBJ=${3:-"exp256 $MODE 완료"}
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
OUT=$($PY -c "import json;print(json.load(open('$CFG'))['out_root'])")/$MODE
LOG=$OUT/notify.log
mkdir -p "$OUT"

echo "[$(date '+%m-%d %H:%M:%S')] DONE 대기 시작: $OUT/DONE" >> "$LOG"
while [ ! -f "$OUT/DONE" ]; do
  # 감시자도 실행기도 없고 DONE 도 없으면 비정상 종료 — 그 사실을 알린다
  if ! pgrep -f "run_cells.py $CFG $MODE" > /dev/null 2>&1 \
     && ! pgrep -f "supervise.sh $CFG $MODE" > /dev/null 2>&1; then
    sleep 120
    [ -f "$OUT/DONE" ] && break
    echo "[$(date '+%m-%d %H:%M:%S')] 실행 프로세스가 없고 DONE 도 없음 — 중단으로 보고" >> "$LOG"
    { echo "실험이 DONE 표식 없이 멈췄습니다."; echo;
      echo "--- 실행 로그 (마지막 40줄) ---"; tail -40 "$OUT/run.log" 2>/dev/null;
    } | $PY $E/tools/notify_mail.py "[중단] $SUBJ" - >> "$LOG" 2>&1
    exit 1
  fi
  sleep 60
done

echo "[$(date '+%m-%d %H:%M:%S')] DONE 확인 — 요약 작성" >> "$LOG"
{
  echo "완료: $(cat "$OUT/DONE")"
  echo "config: $CFG"
  echo
  echo "--- 칸별 소요시간 ---"
  grep "종료 rc=" "$OUT/run.log" 2>/dev/null | sed 's/^/  /'
  echo
  echo "--- 칸별 결과 (L2 / Linf / >8-255 화소비율 / 제약위반) ---"
  $PY - "$OUT" <<'PYEOF'
import sys, os, json, glob
import numpy as np
from PIL import Image
OUT = sys.argv[1]
SRC = "/data2/deepfake/exp256/src256/celeba"
for d in sorted(glob.glob(f"{OUT}/*/")):
    tag = os.path.basename(d.rstrip("/"))
    js = sorted(glob.glob(f"{d}/*.json"))
    if not js: continue
    L2 = Li = p8 = 0.0; nv = 0
    for f in js:
        j = json.load(open(f)); L2 += j["L2"]; Li += j["Linf"]; nv += j.get("viol", 0) > 1e-6
        p = f[:-5] + ".png"; sid = os.path.basename(p)
        if os.path.exists(p) and os.path.exists(f"{SRC}/{sid}"):
            a = np.asarray(Image.open(f"{SRC}/{sid}").convert("RGB"), np.float32)
            b = np.asarray(Image.open(p).convert("RGB"), np.float32)
            p8 += 100 * float((np.abs(a - b) > 8).mean())
    n = len(js)
    print(f"  {tag:14s} n={n}  L2={L2/n:6.3f}  Linf={Li/n:5.1f}  >8={p8/n:5.2f}%  위반={nv}")
PYEOF
  echo
  echo "결과 경로: $OUT"
} | $PY $E/tools/notify_mail.py "$SUBJ" - >> "$LOG" 2>&1
echo "[$(date '+%m-%d %H:%M:%S')] 알림 처리 끝" >> "$LOG"
