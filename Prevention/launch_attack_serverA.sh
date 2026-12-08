#!/bin/bash
set -e
cd /data2/deepfake/DeepFake_Prevention/Prevention
PY=/home/deepfake/miniforge3/envs/instantid/bin/python

echo "=== Launching Attack on Server A (RTX A6000 x 2) ==="
echo "[$(date)] Starting Shard 0/3 on GPU 0 (steps=200)..."
nohup $PY attack_celebahq_test2824_cw8.py --shard 0 --num_shards 3 --gpu 0 --steps 200 > attack_g0.log 2>&1 &
PID0=$!
echo "GPU 0 PID: $PID0"

echo "[$(date)] Starting Shard 1/3 on GPU 1 (steps=200)..."
nohup $PY attack_celebahq_test2824_cw8.py --shard 1 --num_shards 3 --gpu 1 --steps 200 > attack_g1.log 2>&1 &
PID1=$!
echo "GPU 1 PID: $PID1"

echo "Server A background tasks running. Logs: attack_g0.log, attack_g1.log"
