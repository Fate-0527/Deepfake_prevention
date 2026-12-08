#!/bin/bash
set -u
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
O=/data2/deepfake/tauswap; C=/data2/deepfake/clean_swaps_m15
SRC=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq
mkcsv () { python3 - "$1" "$2" <<'PY'
import csv,sys,os
d,out=sys.argv[1],sys.argv[2]
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open(out,'w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'{d}/{i}.png'): w.writerow([i,f'{d}/{i}.png','/data2/deepfake/target_candidates/m1.5.png'])
PY
}
mkcsv $SRC /tmp/gh_clean.csv
mkcsv /data2/deepfake/abl/G3b /tmp/gh_g3b.csv
export CUDA_VISIBLE_DEVICES=0
PAIRS_CSV=/tmp/gh_clean.csv OUT=$C/ghost      ~/miniforge3/envs/simswap/bin/python swap_ghost_pair.py >>/tmp/ghost.log 2>&1
echo "ghost clean = $(ls $C/ghost/*.png 2>/dev/null|wc -l)/17"
PAIRS_CSV=/tmp/gh_g3b.csv  OUT=$O/ghost_G3b   ~/miniforge3/envs/simswap/bin/python swap_ghost_pair.py >>/tmp/ghost.log 2>&1
echo "ghost G3b = $(ls $O/ghost_G3b/*.png 2>/dev/null|wc -l)/17"
python3 notify.py "[DeepFake] Ghost 완료" "clean=$(ls $C/ghost/*.png 2>/dev/null|wc -l)/17  G3b=$(ls $O/ghost_G3b/*.png 2>/dev/null|wc -l)/17"
echo GHOST_DONE
