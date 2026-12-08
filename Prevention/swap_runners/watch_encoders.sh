#!/bin/bash
set -u
# 조건별 인코더 로드 검증: 기대한 인코더가 안 뜨면 즉시 메일 + 공격 중단.
# 08-31 파일 교체로 4조건이 조용히 IRSE 단독 실행된 사고의 재발 방지.
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 60 ssh -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST"
declare -A EXP=( [E_G360]="g360" [E_R50]="r50" [NOIRSE]="g360 r50" [NOG360]="irse r50" )
declare -A FORBID=( [E_G360]="irse r50" [E_R50]="irse g360" [NOIRSE]="irse" [NOG360]="g360" )
declare -A DONE
i=0
while [ $i -lt 1200 ]; do
  for C in E_G360 E_R50 NOIRSE NOG360; do
    [ -n "${DONE[$C]:-}" ] && continue
    log=$($BW "grep -aoE '^\[(g360|irse|r50|fnet)\]' /tmp/rr/$C.log 2>/dev/null | sort -u | tr -d '[]' | tr '\n' ' '" 2>/dev/null)
    [ -z "$log" ] && continue
    miss=""; extra=""
    for e in ${EXP[$C]}; do echo "$log" | grep -qw "$e" || miss="$miss $e"; done
    for e in ${FORBID[$C]}; do echo "$log" | grep -qw "$e" && extra="$extra $e"; done
    DONE[$C]=1
    if [ -n "$miss" ] || [ -n "$extra" ]; then
      python3 notify.py "[DeepFake] ⚠ $C 인코더 불일치 — 중단 필요" \
"조건 $C 의 인코더 구성이 기대와 다릅니다.

기대: ${EXP[$C]}
실제: $log
누락:${miss:- 없음}
금지된 것 포함:${extra:- 없음}

08-31 파일 교체와 같은 사고일 수 있습니다. 결과를 쓰지 마십시오."
      echo "$(date +%H:%M) $C 불일치! 기대=${EXP[$C]} 실제=$log"
    else
      python3 notify.py "[DeepFake] $C 인코더 확인" "조건 $C 정상 로드: $log (기대: ${EXP[$C]})"
      echo "$(date +%H:%M) $C 정상: $log"
    fi
  done
  [ ${#DONE[@]} -ge 4 ] && break
  sleep 120; i=$((i+1))
done
echo WATCH_ENC_DONE
