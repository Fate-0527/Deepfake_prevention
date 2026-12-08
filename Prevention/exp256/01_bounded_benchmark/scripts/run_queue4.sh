#!/bin/bash
# 설계 페어링(csv/clean_celeba.csv = meta/pairs_celeba.csv) 기준 재생성.
# 보유: clean, fs8, fs12 (4모델 완성, 검증됨)
# 생성: init, anti, dfrap, o800e8, o200e8, o800e12
# 모델마다 verify_pairing.py 가 자동 검증하고, 불일치면 즉시 중단한다.
# 재실행해도 완료분은 건너뛴다.
set -u
E=/data2/deepfake/exp256
echo "########## 큐 시작 $(date) ##########"
echo "--- 1단계: klein 2종 전 조건 (조건당 약 15분) ---"
for c in init anti dfrap o800e8 o200e8; do bash $E/run_swap1.sh $c klein4b klein9b || exit 1; done
while [ "$(ls $E/prot/celeba/o800e12/*.png 2>/dev/null|wc -l)" -lt 200 ]; do
  echo "  o800e12 보호본 대기 $(ls $E/prot/celeba/o800e12/*.png 2>/dev/null|wc -l)/200 $(date +%H:%M)"; sleep 300
done
bash $E/run_swap1.sh o800e12 klein4b klein9b || exit 1
echo "########## klein 전 조건 완료 $(date) — 비교표 산출 가능 ##########"
echo "--- 2단계: qwen2511 ---"
for c in o800e8 init anti dfrap o800e12 o200e8; do bash $E/run_swap1.sh $c qwen2511 || exit 1; done
echo "--- 3단계: qwen2509 ---"
for c in o800e8 init anti dfrap o800e12 o200e8; do bash $E/run_swap1.sh $c qwen2509 || exit 1; done
echo "########## QUEUE4_ALL_DONE $(date) ##########"
