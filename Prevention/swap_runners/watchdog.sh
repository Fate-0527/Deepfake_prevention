#!/bin/bash
set -u
# 오류 감시견: 로그 신규 예외 / 프로세스 사망 / 진행 정체를 감지해 즉시 메일.
# 주의: pgrep 패턴이 자기 자신과 일치하지 않도록 프로세스명 대신 산출물·GPU 로 판정한다.
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 60 ssh -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST"
O=/data2/deepfake/tauswap
LOGS="/tmp/es.log /tmp/iid_fix.log /tmp/esvae.log /tmp/agg.log"
declare -A OFF
for L in $LOGS; do OFF[$L]=$( [ -f "$L" ] && wc -c < "$L" || echo 0 ); done
BENIGN='onnxruntime|UserWarning|FutureWarning|CUDAExecutionProvider|error_img|shuf: write error|oneDNN|cuda drivers|TF_ENABLE|Unsupported depth|deprecat'

alert () { python3 notify.py "[DeepFake] ⚠ $1" "$2"; echo "$(date +%H:%M) 경보: $1"; }

last_total=-1; stall=0; i=0
while [ $i -lt 2880 ]; do          # 최대 48시간, 60초 주기
  # 1) 로그 신규 예외
  for L in $LOGS; do
    [ -f "$L" ] || continue
    cur=$(wc -c < "$L")
    if [ "$cur" -gt "${OFF[$L]:-0}" ]; then
      new=$(tail -c +$(( ${OFF[$L]:-0} + 1 )) "$L" | grep -aiE "traceback|^[A-Za-z.]*Error|exception|CUDA out of memory|killed" | grep -avE "$BENIGN" | head -12)
      OFF[$L]=$cur
      [ -n "$new" ] && alert "로그 예외: $(basename $L)" "$L 에 새 예외가 기록됐습니다.

$new"
    fi
  done
  # 2) 진행 정체 (E_R50 VAE 2종이 남은 상태에서 30분 무진전)
  total=0
  for C in E_IRSE E_G360 E_R50; do
    for m in simswap diffface diffswap faceadapter inswapper ipadapter blendswap instantid klein4b qwen2511; do
      total=$(( total + $(ls $O/${m}_$C/*.png 2>/dev/null | wc -l) ))
    done
  done
  if [ "$total" -ge 510 ]; then
    alert "단일 인코더 절제 전량 완료" "30개 조합 × 17장 = 510장 모두 확보됐습니다. 집계로 넘어갑니다."
    break
  fi
  if [ "$total" = "$last_total" ]; then stall=$((stall+1)); else stall=0; last_total=$total; fi
  if [ $stall -ge 30 ]; then       # 30분
    bwmem=$($BW 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' 2>/dev/null)
    alert "진행 정체 30분" "산출물 $total/510 에서 30분간 변화가 없습니다.
Blackwell GPU 사용량: ${bwmem:-확인불가} MiB
로컬 GPU: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')

프로세스가 죽었을 수 있습니다."
    stall=0
  fi
  sleep 60; i=$((i+1))
done
echo WATCHDOG_DONE
