#!/bin/bash
# swap6.sh <보호본디렉터리> <출력접두사>  — VAE 제외 6종 스왑
set -u
SRC=$1; TAG=$2
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
O=/data2/deepfake/idonly_swaps
T=/data2/deepfake/target_candidates/m1.5.png
mkdir -p $O
cd $R
SRC_DIR=$SRC OUT=$O/${TAG}_simswap TARGET=$T CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/simswap/bin/python swap_simswap.py >>/tmp/swap6_$TAG.log 2>&1
SRC_DIR=$SRC OUT=$O/${TAG}_uniface TARGET=$T ~/miniforge3/envs/facefusion/bin/python swap_uniface.py >>/tmp/swap6_$TAG.log 2>&1
B=/tmp/bs112_$TAG; rm -rf $B; mkdir -p $B
/data2/cache/pipeline/envs/instantid_faceswap/bin/python - "$SRC" "$B" <<'PY' >>/tmp/swap6_$TAG.log 2>&1
import sys, cv2, glob, os
from insightface.app import FaceAnalysis
from insightface.utils import face_align
src,out=sys.argv[1],sys.argv[2]
app=FaceAnalysis(name='antelopev2', root='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640,640)); app.det_model.det_thresh=0.05
for p in sorted(glob.glob(src+'/*.png')):
    im=cv2.imread(p); f=app.get(im)
    if not f: continue
    f=sorted(f,key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    cv2.imwrite(f"{out}/{os.path.basename(p)}", face_align.norm_crop(im, landmark=f['kps'], image_size=112))
PY
SRC_DIR=$B OUT=$O/${TAG}_blendswap TARGET=/tmp/m15_t256.png CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/simswap/bin/python swap_blendswap.py >>/tmp/swap6_$TAG.log 2>&1
cd /data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
SRC_DIR=$SRC OUT=$O/${TAG}_instantid TARGET=$T CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/instantid/bin/python swap_instantid_unified.py >>/tmp/swap6_$TAG.log 2>&1
# DiffSwap
D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
cp $SRC/*.png data/portrait_jpg/source/; cp $T data/portrait_jpg/target/
CUDA_VISIBLE_DEVICES=0 python pipeline.py >>/tmp/swap6_$TAG.log 2>&1
mkdir -p $O/${TAG}_diffswap
for d in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do sid=$(basename $d); cp "$d/m1.5.png" $O/${TAG}_diffswap/$sid.png 2>/dev/null; done
# DiffFace
DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
W=/tmp/dfio_$TAG; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
cp $SRC/*.png $W/data/src/
for f in $W/data/src/*.png; do cp $T $W/data/targ/$(basename $f); done
cd $W && CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >>/tmp/swap6_$TAG.log 2>&1
mkdir -p $O/${TAG}_diffface
/usr/bin/python3 - "$W" "$O/${TAG}_diffface" <<'PY'
import sys, glob, os, shutil
w,out=sys.argv[1],sys.argv[2]
ids=[os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{w}/data/src/*.png'))]
for step,sid in enumerate(ids):
    p=f'{w}/output/{step}_3.png'
    if os.path.exists(p): shutil.copy(p, f'{out}/{sid}.png')
PY
for m in simswap uniface blendswap diffswap diffface instantid; do
  echo -n "${TAG}_$m=$(ls $O/${TAG}_$m/*.png 2>/dev/null|wc -l) "
done; echo
