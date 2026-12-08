#!/bin/bash
# ID 축이 (L2, CIDR) 파레토를 지배하고 -0.566 에서도 아직 상승 중이므로 더 밀어본다.
# 그리고 c=62.5 에 절단돼 있어 c 상향도 함께 확인한다(τ 0.95 에서는 c↑가 CIDR↑였다).
E=/data2/deepfake/exp256
bash $E/run_pipeline.sh ID_t70 1.05 -0.700 0.0 1.0 200 5 1000
bash $E/run_pipeline.sh ID_t80 1.05 -0.800 0.0 1.0 200 5 1000
bash $E/run_pipeline.sh ID_c1k 1.05 -0.566 0.0 1.0 200 0 1000
echo "IDPUSH_DONE $(date)"
