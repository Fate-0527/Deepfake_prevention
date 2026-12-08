#!/bin/bash
# 정순 페어링 기준으로 전환 후 남은 작업.
#   보유(정순 완성): init, anti, dfrap, o800e8  ← 4모델 전부
#   필요: clean(CIDR 기준선, 최우선), fs8, fs12, o800e12, o200e8
# klein 을 먼저 전 조건에 돌려 조기에 비교표를 확보한다.
set -u
E=/data2/deepfake/exp256
echo "=== 1단계: clean klein (CIDR 기준선 확보) $(date +%H:%M) ==="
bash $E/run_swap1.sh clean klein4b klein9b
echo "=== 2단계: 나머지 klein ==="
for c in fs8 fs12 o200e8; do bash $E/run_swap1.sh $c klein4b klein9b; done
while [ "$(ls $E/prot/celeba/o800e12/*.png 2>/dev/null|wc -l)" -lt 200 ]; do sleep 120; done
bash $E/run_swap1.sh o800e12 klein4b klein9b
echo "=== klein 전 조건 완료 $(date) ==="
echo "=== 3단계: qwen2511 ==="
for c in clean fs8 fs12 o800e12 o200e8; do bash $E/run_swap1.sh $c qwen2511; done
echo "=== 4단계: qwen2509 ==="
for c in clean fs8 fs12 o800e12 o200e8; do bash $E/run_swap1.sh $c qwen2509; done
echo "QUEUE3_ALL_DONE $(date)"
