#!/bin/bash
# λ 스윕 비율별 완료/오류 알림 (driver_lambda.sh와 독립 동작)
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
declare -A DONE ERR
RATIOS="R41 R21 R11 R12 R14"
LBL_R41="4:1"; LBL_R21="2:1"; LBL_R11="1:1"; LBL_R12="1:2"; LBL_R14="1:4"
while true; do
  alldone=1
  for R in $RATIOS; do
    [ -n "${DONE[$R]:-}" ] && continue
    alldone=0
    n=$($BW "ls /tmp/lam/$R/*.json 2>/dev/null|wc -l" 2>/dev/null)
    n=${n:-0}
    # 오류 감지
    if [ -z "${ERR[$R]:-}" ]; then
      e=$($BW "grep -cE 'Traceback|out of memory|CUDA error' /tmp/lam/$R.log 2>/dev/null" 2>/dev/null)
      if [ "${e:-0}" -gt 0 ]; then
        ERR[$R]=1
        log=$($BW "tail -25 /tmp/lam/$R.log" 2>/dev/null)
        eval "L=\$LBL_$R"
        python3 notify.py "[DeepFake] ⚠️ λ스윕 $L 오류" "비율 $L ($R) 에서 오류가 감지되었습니다. 현재 $n/20 완료.

--- 로그 마지막 25줄 ---
$log"
      fi
    fi
    if [ "$n" -ge 20 ]; then
      DONE[$R]=1
      eval "L=\$LBL_$R"
      stats=$($BW "grep '^\[img' /tmp/lam/$R.log | tail -20" 2>/dev/null)
      nsucc=$(echo "$stats" | grep -c "succ=True")
      python3 notify.py "[DeepFake] ✅ λ스윕 $L 공격 완료" "비율 λ_vae:λ_id = $L ($R)
20/20 완료, 성공 $nsucc/20

--- 이미지별 결과 ---
$stats"
    fi
  done
  [ $alldone -eq 1 ] && break
  sleep 300
done
python3 notify.py "[DeepFake] λ스윕 5비율 공격 전량 완료" "5개 비율(4:1, 2:1, 1:1, 1:2, 1:4) 공격이 모두 끝났습니다. 스왑 단계로 넘어갑니다."
