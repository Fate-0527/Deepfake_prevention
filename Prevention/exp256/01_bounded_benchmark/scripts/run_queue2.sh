#!/bin/bash
# 마감(내일 16시) 안에 최대한 받기 위한 순서.
#  1단계: 빠른 klein 2종을 전 조건에 먼저 돌려 완전한 비교표를 조기 확보 (조건당 15분)
#  2단계: 느린 qwen 을 우선순위 순으로 (조건당 7.5시간)
set -u
E=/data2/deepfake/exp256
echo "=== 1단계: klein 2종 전 조건 ($(date +%H:%M)) ==="
for c in init anti dfrap o800e8 o200e8; do bash $E/run_swap1.sh $c klein4b klein9b; done
while [ "$(ls $E/prot/celeba/o800e12/*.png 2>/dev/null|wc -l)" -lt 200 ]; do sleep 120; done
bash $E/run_swap1.sh o800e12 klein4b klein9b
echo "=== 1단계 완료 $(date) — klein 기반 전체 비교표 가능 ==="

echo "=== 2단계: qwen2511 (우선순위 순) ==="
for c in o800e8 init anti dfrap o800e12 o200e8; do bash $E/run_swap1.sh $c qwen2511; done
echo "=== 3단계: qwen2509 ==="
for c in o800e8 init anti dfrap o800e12 o200e8; do bash $E/run_swap1.sh $c qwen2509; done
echo "QUEUE2_ALL_DONE $(date)"
