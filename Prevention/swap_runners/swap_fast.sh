#!/bin/bash
# swap_fast.sh <소스디렉터리> <태그> <GPU> — SimSwap/UniFace/BlendSwap/InstantID
set -u
SRC=$1; TAG=$2; G=$3
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
O=/data2/deepfake/idonly20_swaps; T=/data2/deepfake/target_candidates/m1.5.png
mkdir -p $O; cd $R
SRC_DIR=$SRC OUT=$O/${TAG}_simswap TARGET=$T CUDA_VISIBLE_DEVICES=$G ~/miniforge3/envs/simswap/bin/python swap_simswap.py >>/tmp/sw_${TAG}_fast.log 2>&1
SRC_DIR=$SRC OUT=$O/${TAG}_uniface TARGET=$T CUDA_VISIBLE_DEVICES=$G ~/miniforge3/envs/facefusion/bin/python swap_uniface.py >>/tmp/sw_${TAG}_fast.log 2>&1
B=/tmp/bs112_$TAG; rm -rf $B; mkdir -p $B
/data2/cache/pipeline/envs/instantid_faceswap/bin/python - "$SRC" "$B" <<'PY' >>/tmp/sw_${TAG}_fast.log 2>&1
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
SRC_DIR=$B OUT=$O/${TAG}_blendswap TARGET=/tmp/m15_t256.png CUDA_VISIBLE_DEVICES=$G ~/miniforge3/envs/simswap/bin/python swap_blendswap.py >>/tmp/sw_${TAG}_fast.log 2>&1
cd /data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
SRC_DIR=$SRC OUT=$O/${TAG}_instantid TARGET=$T CUDA_VISIBLE_DEVICES=$G ~/miniforge3/envs/instantid/bin/python swap_instantid_unified.py >>/tmp/sw_${TAG}_fast.log 2>&1
for m in simswap uniface blendswap instantid; do echo -n "${TAG}_$m=$(ls $O/${TAG}_$m/*.png 2>/dev/null|wc -l) "; done; echo
