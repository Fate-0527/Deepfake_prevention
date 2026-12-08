#!/bin/bash
set -u
# 단계별 완료 감시 → 메일. 실행 중인 드라이버를 수정하지 않고 밖에서 지켜본다.
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
O=/data2/deepfake/tauswap
MODELS="simswap diffface diffswap faceadapter inswapper ipadapter blendswap instantid klein4b qwen2511"
declare -A SENT
count () { ls $O/$1_$2/*.png 2>/dev/null | wc -l; }
done_n () { local c=$1 n=0; for m in $MODELS; do [ "$(count $m $c)" -ge 17 ] && n=$((n+1)); done; echo $n; }
detail () { local c=$1 s=""; for m in $MODELS; do s="$s$m=$(count $m $c) "; done; echo "$s"; }

i=0
while [ $i -lt 1440 ]; do          # 최대 24시간
  all=1
  for C in E_IRSE E_G360 E_R50; do
    n=$(done_n $C)
    if [ "$n" -ge 10 ] && [ -z "${SENT[$C]:-}" ]; then
      python3 notify.py "[DeepFake] 단일인코더 $C 완료 (10/10 모델)" \
"조건 $C 의 스왑이 전부 끝났습니다.

$(detail $C)

보호본: $(ls /data2/deepfake/enc_single/$C/*.png 2>/dev/null|wc -l)/20
남은 조건: $(for X in E_IRSE E_G360 E_R50; do [ -z "${SENT[$X]:-}" ] && [ "$X" != "$C" ] && echo -n "$X "; done)"
      SENT[$C]=1
      echo "$(date +%H:%M) $C 완료 알림 발송"
    fi
    [ "$n" -ge 10 ] || all=0
  done
  if [ $all -eq 1 ]; then
    python3 notify.py "[DeepFake] 단일 인코더 절제 전량 완료" \
"E_IRSE / E_G360 / E_R50 세 조건 × 10모델 전부 완료.

$(for C in E_IRSE E_G360 E_R50; do echo "[$C] $(detail $C)"; done)

이제 양방향 절제표 집계(이중 채점 + 예산 보정)로 넘어갑니다."
    echo "전량 완료 알림 발송"; break
  fi
  sleep 60; i=$((i+1))
done
echo WATCH_DONE
