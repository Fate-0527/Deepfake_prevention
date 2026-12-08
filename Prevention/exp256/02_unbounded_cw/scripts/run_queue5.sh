#!/bin/bash
# Ours 우선 순서. 설계 페어링(csv/pairs_design_celeba.csv) 기준, 모델마다 자동 검증.
# 재실행해도 완료분은 건너뛴다.
set -u
E=/data2/deepfake/exp256
echo "########## 큐5 시작 $(date) — Ours 우선 ##########"
echo "--- 1단계: Ours 3종 klein 마무리 ---"
for c in o200e8 o800e12 o800e8; do bash $E/run_swap1.sh $c klein4b klein9b || exit 1; done
echo "--- 2단계: Ours 3종 qwen2511 ---"
for c in o800e8 o800e12 o200e8; do bash $E/run_swap1.sh $c qwen2511 || exit 1; done
echo "--- 3단계: Ours 3종 qwen2509 ---"
for c in o800e8 o800e12 o200e8; do bash $E/run_swap1.sh $c qwen2509 || exit 1; done
echo "########## Ours 전 모델 완료 $(date) ##########"
echo "--- 4단계: 비교군 qwen2511 ---"
for c in init anti dfrap; do bash $E/run_swap1.sh $c qwen2511 || exit 1; done
echo "--- 5단계: 비교군 qwen2509 ---"
for c in init anti dfrap; do bash $E/run_swap1.sh $c qwen2509 || exit 1; done
echo "########## QUEUE5_ALL_DONE $(date) ##########"
