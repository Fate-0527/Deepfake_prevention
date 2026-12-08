#!/bin/bash
GPU=$1; shift
for pair in "$@"; do
  SRC="${pair%%:*}"; M="${pair##*:}"
  EXTRA=""
  [ "$M" = "linf" ] && EXTRA="EPS=0.25"     # 64/255 cap so the target is reachable
  echo "=== [GPU$GPU] $SRC / $M ==="
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU \
    SRC=$SRC METHOD=$M TAU=0.25 STEPS=150 BSEARCH=4 C_INIT=3e4 $EXTRA \
    /data2/cache/pipeline/envs/protect_image/bin/python celeba_study/attack_unified.py 2>&1 \
    | grep -E "SRC=|round|NO SUCCESS|^\{|saved"
done
echo "GPU$GPU DONE"
