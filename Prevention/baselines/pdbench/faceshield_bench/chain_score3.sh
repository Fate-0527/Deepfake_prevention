#!/bin/bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/pdbench/faceshield_bench
echo "scoring6..." > score_status3.txt
CUDA_VISIBLE_DEVICES="" /data2/cache/pipeline/envs/instantid_faceswap/bin/python score_fs.py > report.txt 2>&1
echo "SCORING_DONE" >> score_status3.txt
