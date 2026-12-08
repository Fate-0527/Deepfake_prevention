#!/bin/bash
# 경량 3종(SimSwap/UniFace/BlendSwap) × 4방어 — DiffFace 여유 메모리 활용
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
T=/data2/deepfake/target_candidates/m1.5.png
O=/data2/deepfake/bench_m15
P=/data2/deepfake/protected_m15
for D in dfrap faceshield ours_t010 ours_t025; do
  SRC_DIR=$P/$D OUT=$O/simswap_$D TARGET=$T CUDA_VISIBLE_DEVICES=0 \
    ~/miniforge3/envs/simswap/bin/python swap_simswap.py > /tmp/lb_ss_$D.log 2>&1
  SRC_DIR=$P/$D OUT=$O/uniface_$D TARGET=$T \
    ~/miniforge3/envs/facefusion/bin/python swap_uniface.py > /tmp/lb_uf_$D.log 2>&1
  # BlendSwap은 112 정렬 소스 필요 → 보호본에서 즉석 생성
  B=/tmp/bs112_$D; rm -rf $B; mkdir -p $B
  /data2/cache/pipeline/envs/instantid_faceswap/bin/python - "$P/$D" "$B" <<'PY' > /tmp/lb_bsprep_$D.log 2>&1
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
  SRC_DIR=$B OUT=$O/blendswap_$D TARGET=/tmp/m15_t256.png CUDA_VISIBLE_DEVICES=0 \
    ~/miniforge3/envs/simswap/bin/python swap_blendswap.py > /tmp/lb_bs_$D.log 2>&1
  python3 notify.py "[DeepFake] 경량3종 x $D 완료" "SimSwap/UniFace/BlendSwap x $D 완료
  simswap=$(ls $O/simswap_$D/*.png 2>/dev/null|wc -l) uniface=$(ls $O/uniface_$D/*.png 2>/dev/null|wc -l) blendswap=$(ls $O/blendswap_$D/*.png 2>/dev/null|wc -l)

$(python3 status.py 2>/dev/null)"
done
