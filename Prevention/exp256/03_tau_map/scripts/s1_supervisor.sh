#!/bin/bash
# 1단계 감시자. 80시간 작업이 중간에 죽어도 스스로 복구한다.
# - 워커 2개(GPU0/GPU1)를 띄우고 60초마다 생존 확인
# - 죽어 있고 큐가 남았으면 재시작 (재개는 조합·이미지 단위로 자동)
# - 49조합 전부 6/6 이 되면 종료
# 이 스크립트 자체는 setsid 로 띄워 터미널과 분리한다.
set -u
E=/data2/deepfake/exp256
SUP=$E/logs/s1/supervisor.log
log () { echo "[$(date '+%m-%d %H:%M:%S')][sup] $*" >> $SUP; }

done_count () {
  local n=0
  while read -r TAG _ _; do
    [ -z "${TAG:-}" ] && continue
    [ "$(ls $E/s1/$TAG/*.png 2>/dev/null | wc -l)" -ge 6 ] && n=$((n+1))
  done < $E/s1/combos.txt
  echo $n
}

alive () { pgrep -f "s1_worker.sh $1\$" > /dev/null 2>&1; }

log "=== 감시자 시작 (PID $$) ==="
RESTARTS=0
while :; do
  D=$(done_count)
  if [ "$D" -ge 49 ]; then
    log "전체 49/49 완료. 감시자 종료"
    echo "S1_ALL_DONE $(date)" >> $SUP
    break
  fi
  for G in 0 1; do
    if ! alive $G; then
      # 큐에 미완 조합이 남았는지 확인
      REMAIN=0
      while read -r TAG _ _; do
        [ -z "${TAG:-}" ] && continue
        [ "$(ls $E/s1/$TAG/*.png 2>/dev/null | wc -l)" -ge 6 ] || REMAIN=$((REMAIN+1))
      done < $E/s1/queue_gpu$G.txt
      if [ "$REMAIN" -gt 0 ]; then
        RESTARTS=$((RESTARTS+1))
        log "워커$G 중단 감지 (미완 $REMAIN조합) — 재시작 #$RESTARTS"
        setsid nohup bash $E/s1_worker.sh $G >> $E/logs/s1/worker${G}_stdout.log 2>&1 < /dev/null &
        disown
        sleep 10
      fi
    fi
  done
  [ $(( $(date +%s) % 1800 )) -lt 70 ] && log "진행 $D/49 조합 완료 (재시작 누적 $RESTARTS회)"
  sleep 60
done
