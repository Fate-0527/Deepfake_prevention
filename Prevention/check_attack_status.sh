#!/bin/bash
echo "================================================================="
echo "        CelebA-HQ Test Set 2,824 Bounded C&W Attack Status        "
echo "================================================================="

echo -e "\n--- [1] Server A (RTX A6000 x 2) Status ---"
nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader

echo -e "\nServer A GPU 0 Log Tail:"
tail -n 2 /data2/deepfake/DeepFake_Prevention/Prevention/attack_g0.log 2>/dev/null || echo "Not started yet"

echo -e "\nServer A GPU 1 Log Tail:"
tail -n 2 /data2/deepfake/DeepFake_Prevention/Prevention/attack_g1.log 2>/dev/null || echo "Not started yet"

echo -e "\n--- [2] Blackwell Server (RTX PRO 6000 Blackwell) Status ---"
sshpass -p "$BW_PASS" ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 -p 2222 deepfake@BLACKWELL_HOST '
nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader
echo "Blackwell Log Tail:"
tail -n 2 /home/deepfake/Proactive_Defense/attack_bw.log 2>/dev/null || echo "Not started yet"
' 2>/dev/null

echo -e "\n--- [3] Syncing Blackwell results to Server A ---"
sshpass -p "$BW_PASS" rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/home/deepfake/fsbench/prot/celebahq_test2824_cw8/ /data2/deepfake/fsbench/prot/celebahq_test2824_cw8/ 2>/dev/null || true

echo -e "\n--- [4] Auto Work-Stealing Daemon Status ---"
ps aux | grep "[a]uto_work_steal_daemon.py" > /dev/null && echo "Daemon: RUNNING (Auto sync & Work-Steal active)" || echo "Daemon: STOPPED"
tail -n 1 /data2/deepfake/DeepFake_Prevention/Prevention/auto_work_steal.log 2>/dev/null

echo -e "\n--- [5] Overall Progress ---"
DONE_COUNT=$(ls /data2/deepfake/fsbench/prot/celebahq_test2824_cw8/*.png 2>/dev/null | wc -l)
TOTAL=2824
PERCENT=$(awk -v d="$DONE_COUNT" -v t="$TOTAL" 'BEGIN { printf "%.2f", (d/t)*100 }')
echo "Completed: $DONE_COUNT / $TOTAL images ($PERCENT%)"
echo "================================================================="

