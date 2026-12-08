#!/bin/bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/pdbench/faceshield_bench
# wait until both generation runs print their DONE marker
while true; do
  c=$(grep -c FS_BASELINES_DONE log_celebahq.txt 2>/dev/null)
  v=$(grep -c FS_BASELINES_DONE log_vggface2hq.txt 2>/dev/null)
  if [ "$c" -ge 1 ] && [ "$v" -ge 1 ]; then break; fi
  sleep 30
done
echo "BOTH_GEN_DONE, scoring..." > score_status.txt
CUDA_VISIBLE_DEVICES="" /data2/cache/pipeline/envs/instantid_faceswap/bin/python score_fs.py > report.txt 2>&1
echo "SCORING_DONE" >> score_status.txt
