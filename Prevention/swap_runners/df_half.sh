#!/bin/bash
# df_half.sh <방어명> <샤드 0|1> <GPU>
set -u
DEFN=$1; SH=$2; G=$3
DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
T=/data2/deepfake/target_candidates/m1.5.png
OUTROOT=/data2/deepfake/bench_m15
W=/tmp/dfb_${DEFN}_${SH}
rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
i=0
for p in $(ls /data2/deepfake/protected_m15/$DEFN/*.png | sort); do
  if [ $((i % 2)) -eq $SH ]; then cp "$p" $W/data/src/; fi
  i=$((i+1))
done
for f in $W/data/src/*.png; do cp $T $W/data/targ/$(basename $f); done
echo "[$DEFN/$SH] src=$(ls $W/data/src/*.png|wc -l) targ=$(ls $W/data/targ/*.png|wc -l) GPU=$G"
cd $W && CUDA_VISIBLE_DEVICES=$G ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >> /tmp/dfblog_${DEFN}_${SH}.log 2>&1
mkdir -p $OUTROOT/diffface_$DEFN
/usr/bin/python3 - "$W" "$OUTROOT/diffface_$DEFN" <<'PY'
import sys, glob, os, shutil
w, out = sys.argv[1], sys.argv[2]
ids=[os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{w}/data/src/*.png'))]
n=0
for step,sid in enumerate(ids):
    p=f'{w}/output/{step}_3.png'
    if os.path.exists(p): shutil.copy(p, f'{out}/{sid}.png'); n+=1
print(f'mapped {n}')
PY
