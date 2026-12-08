#!/bin/bash
# run_step.sh <이름> <출력디렉터리> <기대장수> <실행명령...>
# 완료/실패 시 메일 발송. 실패하면 로그 꼬리를 본문에 첨부.
NAME="$1"; OUT="$2"; EXPECT="$3"; shift 3
LOG=/tmp/step_$(echo "$NAME"|tr -c 'a-zA-Z0-9' '_').log
NOTIFY=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/notify.py
T0=$(date +%s)
echo "[$(date)] START $NAME" >> /tmp/pipeline_master.log
"$@" > "$LOG" 2>&1
RC=$?
N=$(ls "$OUT"/*.png 2>/dev/null | wc -l)
DT=$(( $(date +%s) - T0 ))
if [ "$RC" -eq 0 ] && [ "$N" -ge "$EXPECT" ]; then
  echo "[$(date)] OK $NAME ($N/$EXPECT, ${DT}s)" >> /tmp/pipeline_master.log
  python3 "$NOTIFY" "[DeepFake] ✅ $NAME 완료" "$NAME 완료
생성: $N/$EXPECT 장
소요: $((DT/60))분 $((DT%60))초
출력: $OUT

$(python3 /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/status.py 2>/dev/null)"
else
  echo "[$(date)] FAIL $NAME (rc=$RC, $N/$EXPECT)" >> /tmp/pipeline_master.log
  python3 "$NOTIFY" "[DeepFake] ❌ $NAME 실패" "$NAME 실패

종료코드: $RC
생성: $N/$EXPECT 장
소요: $((DT/60))분

--- 로그 마지막 40줄 ---
$(grep -vE 'it/s|%\|' "$LOG" | tail -40)

$(python3 /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/status.py 2>/dev/null)"
fi
