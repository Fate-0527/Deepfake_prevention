#!/bin/bash
# [B] DiT 4종 × CMUA — Blackwell. 타인 작업(attn_cw 반복문, 원격 PID 2802839)이 완전히 끝난 뒤에만 시작한다
# (반복문 사이 틈에 GPU 를 잡으면 다음 회차가 OOM). 이후는 run_swap1.sh 의 메모리 대기·페어링 검증을 그대로 쓴다.
set -u; E=/data2/deepfake/exp256
BW="ssh -n -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST"
while :; do
  r=$(timeout 60 $BW "kill -0 2802839 2>/dev/null && echo busy || echo free" 2>/dev/null | tr -d '\r')
  [ "$r" = free ] && break
  echo "  [대기] Blackwell 타인 반복문 진행 중 ($r) $(date '+%m-%d %H:%M')"; sleep 600
done
echo "[B/DiT] 시작 $(date)"
bash $E/run_swap1.sh cmua klein4b klein9b qwen2511 qwen2509
echo "[B/DiT] 종료 $(date)"
{ echo "B — DiT 4종 × CMUA 스왑 종료"; echo; for m in klein4b klein9b qwen2511 qwen2509; do
    printf "  %-9s %3d/200\n" $m "$(ls $E/swaps/celeba/cmua/$m/*.png 2>/dev/null | wc -l)"; done; } | \
  PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python $E/tools/notify_mail_attach.py "[exp256] B DiT×CMUA 스왑 종료" - >> $E/runs/b_256cmua/mail.log 2>&1
