#!/bin/bash
# c 이진탐색을 끝까지 수렴시킨다. 프로브로 경계가 c≈16 임을 알아냈으므로
# 하한이 경계 아래로 내려가도록 c_init/bsearch 를 잡아 양쪽에서 끼운다.
#   CB64  : c_init=64,   bsearch=6 -> 하한 64/2^5 = 2    (경계 16 을 안쪽에 둠)
#   CB9   : c_init=1000, bsearch=9 -> 하한 1000/2^8=3.9  (문헌 기본값 9라운드)
# 둘이 같은 c 로 수렴하면 수렴이 c_init 에 무관함을 보인 것이고,
# 현행 UB_t95(c_init=1000, bsearch=5, 절단 62.5)와의 차이가 절단 비용이다.
E=/data2/deepfake/exp256
W=${1:-0}
while [ "$W" -gt 0 ] && kill -0 "$W" 2>/dev/null; do sleep 120; done
echo "=== c 수렴 검증 시작 $(date) ==="
bash $E/run_pipeline.sh CB64 0.95 -0.12 1.0 1.0 200 6 64
bash $E/run_pipeline.sh CB9  0.95 -0.12 1.0 1.0 200 9 1000
echo "CSEARCH_DONE $(date)"
