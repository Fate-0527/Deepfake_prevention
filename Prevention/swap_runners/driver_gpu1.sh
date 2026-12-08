#!/bin/bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
R=./run_step.sh
# DiffFace clean 200 (~7시간)
D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
cd $D && rm -rf data/src data/targ output && mkdir -p data/src data/targ output
cp /data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq/*.png data/src/
for f in data/src/*.png; do cp /data2/deepfake/target_candidates/m1.5.png data/targ/$(basename $f); done
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
CUDA_VISIBLE_DEVICES=1 $R "DiffFace clean 200" "$D/output" 200 \
  env -C $D ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0
