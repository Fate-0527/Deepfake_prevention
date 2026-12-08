#!/bin/bash
# 256·200장 채점 → 끝나면 결과표 메일. 실패해도 그 사실을 메일로 알린다.
set -u
E=/data2/deepfake/exp256
P=/home/deepfake/miniforge3/envs/instantid/bin/python
OUT=$E/results/score200_256.md
LOG=$E/results/score200_256.log
t0=$(date +%s)
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" $P $E/score_200_256.py "$OUT" > "$LOG" 2>&1
rc=$?
el=$(( $(date +%s) - t0 ))
BODY=/tmp/score200_mail.txt
if [ $rc -eq 0 ] && [ -f "$OUT" ]; then
  { echo "256 · 정본 200장 채점이 끝났습니다.  소요 $((el/60))분 $((el%60))초"
    echo; echo "결과 파일: $OUT"; echo
    sed 's/^```$//' "$OUT"
  } > $BODY
  SUBJ="[exp256] 256·200장 채점 완료 ($((el/60))분)"
else
  { echo "채점이 실패했습니다 (rc=$rc, $((el/60))분 $((el%60))초 경과)."; echo
    echo "--- 로그 마지막 60줄 ---"; tail -60 "$LOG"
  } > $BODY
  SUBJ="[exp256][실패] 256·200장 채점"
fi
PYTHONNOUSERSITE=1 $P $E/tools/notify_mail_attach.py "$SUBJ" "$BODY" "$OUT" >> "$LOG" 2>&1
echo "[chain] 종료 rc=$rc $(date)" >> "$LOG"
