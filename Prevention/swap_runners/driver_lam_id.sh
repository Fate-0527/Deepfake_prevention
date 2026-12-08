#!/bin/bash
# λ스윕 ID 모델 스왑: UniFace/BlendSwap/DiffSwap × 3비율 (평탄성 확인용)
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
O=/data2/deepfake/lamswap; T=/data2/deepfake/target_candidates/m1.5.png
mkdir -p $O
for R in R41 R21 R11; do
  S=/tmp/lamid_$R
  SRC_DIR=$S OUT=$O/uniface_$R TARGET=$T ~/miniforge3/envs/facefusion/bin/python swap_uniface.py >>/tmp/lamid.log 2>&1
  B=/tmp/lambs_$R; rm -rf $B; mkdir -p $B
  /data2/cache/pipeline/envs/instantid_faceswap/bin/python - "$S" "$B" <<'PY' >>/tmp/lamid.log 2>&1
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
  SRC_DIR=$B OUT=$O/blendswap_$R TARGET=/tmp/m15_t256.png CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/simswap/bin/python swap_blendswap.py >>/tmp/lamid.log 2>&1
  D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
  export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
  cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
  cp $S/*.png data/portrait_jpg/source/; cp $T data/portrait_jpg/target/
  CUDA_VISIBLE_DEVICES=1 python pipeline.py >>/tmp/lamid.log 2>&1
  mkdir -p $O/diffswap_$R
  for d in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do sid=$(basename $d); cp "$d/m1.5.png" $O/diffswap_$R/$sid.png 2>/dev/null; done
  cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
  python3 notify.py "[DeepFake] λ스윕 ID스왑 $R 완료" "비율 $R: uniface=$(ls $O/uniface_$R/*.png 2>/dev/null|wc -l) blendswap=$(ls $O/blendswap_$R/*.png 2>/dev/null|wc -l) diffswap=$(ls $O/diffswap_$R/*.png 2>/dev/null|wc -l) / 17"
done
echo LAM_ID_SWAPS_DONE
