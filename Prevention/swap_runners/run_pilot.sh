#!/bin/bash
# run_pilot.sh <로컬CSV> <출력루트> <태그> — 로컬 6종 파일럿
set -u
P=$1; O=$2; TAG=$3
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
cd $R; mkdir -p $O
PAIRS_CSV=$P OUT=$O/simswap CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/simswap/bin/python swap_simswap_pair.py >>/tmp/pilot_$TAG.log 2>&1
PAIRS_CSV=$P OUT=$O/uniface ~/miniforge3/envs/facefusion/bin/python swap_uniface_pair.py >>/tmp/pilot_$TAG.log 2>&1
PAIRS_CSV=$P STAGE=/tmp/bs_$TAG /data2/cache/pipeline/envs/instantid_faceswap/bin/python prep_blendswap_pairs.py >>/tmp/pilot_$TAG.log 2>&1
STAGE=/tmp/bs_$TAG OUT=$O/blendswap CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/simswap/bin/python swap_blendswap_pair.py >>/tmp/pilot_$TAG.log 2>&1
cd /data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
PAIRS_CSV=$P OUT=$O/instantid CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/instantid/bin/python $R/swap_instantid_pair.py >>/tmp/pilot_$TAG.log 2>&1
# DiffFace
DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
W=/tmp/dff_$TAG; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
python3 - "$P" "$W" <<'PY'
import csv, sys
from PIL import Image
rows=list(csv.DictReader(open(sys.argv[1]))); w=sys.argv[2]
for r in rows:
    Image.open(r['source']).convert('RGB').save(f"{w}/data/src/{r['pair_id']}.png")
    Image.open(r['target']).convert('RGB').save(f"{w}/data/targ/{r['pair_id']}.png")
PY
cd $W && CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >>/tmp/pilot_$TAG.log 2>&1
mkdir -p $O/diffface
python3 - "$W" "$O/diffface" <<'PY'
import sys, glob, os, shutil
w,out=sys.argv[1],sys.argv[2]
ids=[os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{w}/data/src/*.png'))]
for step,pid in enumerate(ids):
    p=f'{w}/output/{step}_3.png'
    if os.path.exists(p): shutil.copy(p, f'{out}/{pid}.png')
PY
# DiffSwap
D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
python3 - "$P" "$D" <<'PY'
import csv, sys
from PIL import Image
rows=list(csv.DictReader(open(sys.argv[1]))); d=sys.argv[2]
for r in rows:
    Image.open(r['source']).convert('RGB').resize((512,512)).save(f"{d}/data/portrait_jpg/source/{r['pair_id']}.jpg")
    Image.open(r['target']).convert('RGB').resize((512,512)).save(f"{d}/data/portrait_jpg/target/{r['pair_id']}.jpg")
PY
export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
cd $D && DIFFSWAP_PAIRED=1 DIFFSWAP_GPU=1 python pipeline.py >>/tmp/pilot_$TAG.log 2>&1
mkdir -p $O/diffswap
for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do pid=$(basename $dd); cp "$dd/$pid.png" $O/diffswap/$pid.png 2>/dev/null; done
cd $R
for m in simswap uniface blendswap diffswap diffface instantid; do echo -n "$m=$(ls $O/$m/*.png 2>/dev/null|wc -l) "; done; echo
echo PILOT_LOCAL_DONE
