#!/bin/bash
# 진행 상황 한눈에 보기:  bash /data2/deepfake/exp256/status.sh
E=/data2/deepfake/exp256
CONDS="clean ours8 ours12 fs8 fs12 init anti dfrap"
MODELS="klein4b klein9b qwen2511 qwen2509"
echo "=========== $(date '+%m-%d %H:%M') ==========="

echo "[1] 보호본 (목표 각 200장)"
for ds in celeba vgg; do
  printf "  %-7s" $ds
  for t in ours8 ours12 fs8 fs12 init anti dfrap; do
    printf " %s=%-3s" $t $(ls $E/prot/$ds/$t/*.png 2>/dev/null | wc -l)
  done; echo
done

echo "[2] 스왑 (목표 각 200장)"
tot=0
for ds in celeba vgg; do
  for cond in $CONDS; do
    line=""; sum=0
    for m in $MODELS; do
      n=$(ls $E/swaps/$ds/$cond/$m/*.png 2>/dev/null | wc -l); sum=$((sum+n)); tot=$((tot+n))
      line="$line $m=$n"
    done
    [ "$sum" -gt 0 ] && printf "  %-7s %-7s%s\n" $ds $cond "$line"
  done
done
echo "  합계 $tot / 12800  (2 데이터셋 x 8 조건 x 4 모델 x 200장)"

echo "[3] 실행 중"
ps -eo etime,args | grep -E "run_main.sh|attack_eot_pilot|prot_baselines|dfrap_batch|torchrun|ssh -p 2222" | grep -v grep | cut -c1-95 | sed 's/^/  /' | head -6

echo "[4] GPU"
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | sed 's/^/  로컬 GPU/'
echo -n "  Blackwell "
timeout 20 ssh -p 2222 deepfake@BLACKWELL_HOST 'nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader' 2>/dev/null || echo "(응답 없음)"

echo "[5] 최근 로그"
for f in $(ls -t $E/logs/*.log 2>/dev/null | head -3); do
  echo "  --- $(basename $f)"
  tr '\r' '\n' < "$f" | grep -vE "^\s*$" | tail -2 | sed 's/^/    /'
done
