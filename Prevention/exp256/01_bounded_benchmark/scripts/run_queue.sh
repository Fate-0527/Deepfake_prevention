#!/bin/bash
# 사용자가 정한 순서대로 Blackwell 스왑을 직렬 실행한다.
#   1) Ours 800 e12   2) Ours 200 e8   3) (화질 지표는 보호본만으로 별도 산출)
#   4) 페어링 오류로 폐기한 비교군 재생성
# 보호본은 별도 프로세스가 병렬 생성하므로, 여기서는 준비될 때까지 기다린다.
set -u
E=/data2/deepfake/exp256
wait_prot () {  # 조건명
  while [ "$(ls $E/prot/celeba/$1/*.png 2>/dev/null|wc -l)" -lt 200 ]; do sleep 300; done
}
# e8 스왑이 돌고 있으면 비켜준다(완료분은 유지되고 나중에 이어서 돈다)
pkill -f "run_ours800.sh 8" 2>/dev/null
ssh -p 2222 deepfake@BLACKWELL_HOST 'pkill -f "qwen_batch_lora_pair|klein_swap_pair"' 2>/dev/null
sleep 10

echo "=== [1/4] Ours 800 e12 ==="
wait_prot o800e12
bash $E/run_ours800.sh 12

echo "=== [2/4] Ours 200 e8 ==="
wait_prot o200e8
COND=o200e8 bash $E/run_swap_cond.sh o200e8

echo "=== [4/4] 비교군 재생성 (페어링 수정본) ==="
bash $E/run_bench.sh celeba

echo "QUEUE_ALL_DONE $(date)"
