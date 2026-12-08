#!/bin/bash
set -e
cd /home/deepfake/Proactive_Defense
PY=/home/deepfake/miniforge3/envs/instantid/bin/python

echo "=== Launching Attack on Blackwell (RTX PRO 6000 Blackwell) ==="
echo "[$(date)] Starting Shard 2/3 on GPU 0 (steps=200)..."
nohup $PY attack_celebahq_test2824_cw8.py --shard 2 --num_shards 3 --gpu 0 --steps 200 > attack_bw.log 2>&1 &
PID_BW=$!
echo "Blackwell GPU 0 PID: $PID_BW"
echo "Blackwell background task running. Log: /home/deepfake/Proactive_Defense/attack_bw.log"
