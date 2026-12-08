#!/bin/bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/pdbench/faceshield_bench
while ! grep -q FS_BASELINES_DONE log_vggface2hq.txt 2>/dev/null; do sleep 30; done
echo "VGG_REGEN_DONE, rescoring..." > score_status2.txt
CUDA_VISIBLE_DEVICES="" /data2/cache/pipeline/envs/instantid_faceswap/bin/python score_fs.py > report.txt 2>&1
echo "SCORING_DONE" >> score_status2.txt
