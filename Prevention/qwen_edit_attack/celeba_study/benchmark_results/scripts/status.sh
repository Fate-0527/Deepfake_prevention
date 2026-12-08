#!/bin/bash
# 전체 실험 진행 상황 한눈에 보기.  사용법:  bash status.sh   /   watch -n 30 bash status.sh
BW="ssh -p 2222 -o ConnectTimeout=8 deepfake@BLACKWELL_HOST"
echo "═══════ $(date '+%m/%d %H:%M:%S') ═══════"

echo "── 공격(노이즈 생성) ──"
for d in /tmp/exp/sweep_* /tmp/exp/prot_2term; do
  [ -d "$d" ] && printf "  %-24s %s장\n" "$(basename $d)" "$(ls $d/*.png 2>/dev/null|wc -l)"
done

echo "── 실행중 프로세스 ──"
pgrep -af "attack_2term|qwen_batch|instantid_batch|proper_simswap" 2>/dev/null \
  | grep -v pgrep | sed 's#/[^ ]*/##g' | awk '{print "  "$0}' | head -6
[ -z "$(pgrep -f 'attack_2term|qwen_batch|instantid_batch')" ] && echo "  (로컬 유휴)"

echo "── 최신 tqdm 진행률 ──"
for f in $(ls -t /tmp/sweep_*_sh*.log /tmp/2term_sh*.log 2>/dev/null | head -2); do
  line=$(tail -c 3000 "$f" 2>/dev/null | tr '\r' '\n' | grep -E "%\|" | tail -1)
  [ -n "$line" ] && printf "  %-22s %s\n" "$(basename $f)" "$(echo $line | cut -c1-70)"
done

echo "── 스왑 결과 ──"
printf "  InstantID(sweep)  %s/40\n" "$(ls /tmp/exp/sweepswap_iid/*/*.png 2>/dev/null|wc -l)"
printf "  Qwen(Blackwell)   %s\n" "$($BW 'ls ~/sweepswaps/*/*.png 2>/dev/null|wc -l' 2>/dev/null)"

echo "── GPU ──"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | awk '{print "  로컬 GPU"$0}'
$BW 'nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader' 2>/dev/null | awk '{print "  Blackwell  "$0}'
