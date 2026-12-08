#!/bin/bash
# 우선순위: Ours e8 (800스텝·200스텝) 를 DiT 4종 전부 → 그 다음 비교군(init/anti/dfrap)
#           → 마지막에 Ours e12. FaceShield 는 이미 4종 완료라 제외.
# 설계 페어링 기준, 모델마다 자동 검증. 재실행 시 완료분 건너뜀.
set -u
E=/data2/deepfake/exp256
# 진행 중인 스왑이 있으면 끝날 때까지 기다린다(원격 출력 디렉터리 충돌 방지)
echo "########## 큐6 시작 $(date) ##########"
echo "--- 1단계: Ours e8 2종 klein 마무리 ---"
for c in o200e8 o800e8; do bash $E/run_swap1.sh $c klein4b klein9b || exit 1; done
echo "--- 2단계: Ours e8 2종 qwen2511 ---"
for c in o800e8 o200e8; do bash $E/run_swap1.sh $c qwen2511 || exit 1; done
echo "--- 3단계: Ours e8 2종 qwen2509 ---"
for c in o800e8 o200e8; do bash $E/run_swap1.sh $c qwen2509 || exit 1; done
echo "########## Ours e8 2종 DiT 4모델 완료 $(date) ##########"
echo "--- 4단계: 비교군 qwen2511 (init/anti/dfrap) ---"
for c in init anti dfrap; do bash $E/run_swap1.sh $c qwen2511 || exit 1; done
echo "--- 5단계: 비교군 qwen2509 ---"
for c in init anti dfrap; do bash $E/run_swap1.sh $c qwen2509 || exit 1; done
echo "########## 비교군 완료 $(date) ##########"
echo "--- 6단계: Ours e12 (후순위) ---"
bash $E/run_swap1.sh o800e12 klein4b klein9b qwen2511 qwen2509 || exit 1
echo "########## QUEUE6_ALL_DONE $(date) ##########"
