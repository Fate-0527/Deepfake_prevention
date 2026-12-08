#!/bin/bash
# $1 = GPU id, $2... = "SRC:METHOD" pairs
GPU=$1; shift
for pair in "$@"; do
  SRC="${pair%%:*}"; M="${pair##*:}"
  echo "=== [GPU$GPU] $SRC / $M ==="
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU \
    SRC=$SRC METHOD=$M STEPS=150 BSEARCH=4 \
    /data2/cache/pipeline/envs/protect_image/bin/python celeba_study/attack_unified.py 2>&1 \
    | grep -E "SRC=|round|NO SUCCESS|^\{|saved"
done
echo "GPU$GPU DONE"
