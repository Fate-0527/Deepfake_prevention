#!/bin/bash
E=/data2/deepfake/exp256
while ! grep -q "VAEOFF_DONE" $E/logs/vaeoff.log 2>/dev/null; do sleep 180; done
bash $E/run_ratio.sh
/data2/cache/pipeline/envs/frscore/bin/python $E/summarize_all.py 2>&1 | grep -viE "warning|download"
echo "RATIO_ALL_DONE $(date)"
