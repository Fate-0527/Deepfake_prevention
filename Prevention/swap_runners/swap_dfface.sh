#!/bin/bash
# swap_dfface.sh <소스디렉터리> <태그> <GPU> — DiffFace 전용 (작업디렉터리 태그별 분리)
set -u
SRC=$1; TAG=$2; G=$3
O=/data2/deepfake/idonly20_swaps; T=/data2/deepfake/target_candidates/m1.5.png
DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
W=/tmp/dfio_$TAG; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
cp $SRC/*.png $W/data/src/
for f in $W/data/src/*.png; do cp $T $W/data/targ/$(basename $f); done
cd $W && CUDA_VISIBLE_DEVICES=$G ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >>/tmp/sw_${TAG}_dff.log 2>&1
mkdir -p $O/${TAG}_diffface
/usr/bin/python3 - "$W" "$O/${TAG}_diffface" <<'PY'
import sys, glob, os, shutil
w,out=sys.argv[1],sys.argv[2]
ids=[os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{w}/data/src/*.png'))]
for step,sid in enumerate(ids):
    p=f'{w}/output/{step}_3.png'
    if os.path.exists(p): shutil.copy(p, f'{out}/{sid}.png')
PY
echo "${TAG}_diffface=$(ls $O/${TAG}_diffface/*.png 2>/dev/null|wc -l)"
