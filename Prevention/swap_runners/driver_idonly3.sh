#!/bin/bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
# 보호본 3조건 완료 대기
i=0
while [ $i -lt 60 ]; do
  n=0; for N in A1 A2 A3; do n=$((n+$(ls /data2/deepfake/idonly/$N/*.png 2>/dev/null|wc -l))); done
  [ "$n" -ge 9 ] && break; sleep 60; i=$((i+1))
done
for N in A1 A2 A3; do
  ./swap6.sh /data2/deepfake/idonly/$N $N
  python3 notify.py "[DeepFake] ArcFace단독 $N — 6모델 스왑 완료" "조건 $N 스왑 완료

$(for m in simswap uniface blendswap diffswap diffface instantid; do echo "  $m: $(ls /data2/deepfake/idonly_swaps/${N}_$m/*.png 2>/dev/null|wc -l)/3"; done)"
done
python3 notify.py "[DeepFake] ArcFace단독 커버리지 테스트 전체 완료" "A1/A2/A3 x 6모델 스왑 모두 완료. 지표 집계와 그리드 생성으로 넘어갑니다."
