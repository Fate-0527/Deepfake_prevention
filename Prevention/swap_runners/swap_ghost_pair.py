# -*- coding: utf-8 -*-
"""Ghost(AEI-Net) 페어 러너. 원 저장소 inference.py 의 image_to_image 경로를 그대로 따른다.
신원 인코더: IResNet-100 ms1mv3 (arcface_model/backbone.pth) — 우리 손실항에 없는 제4 인코더.
env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR], [GHOST_G]
"""
import sys, os, time, cv2, torch, numpy as np
RUN = '/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners'
GH  = '/data2/deepfake/DeepFake_Prevention/Prevention/Ghost'
sys.path.insert(0, RUN)
from pairs_util import load_pairs, out_path
PAIRS = load_pairs()

os.chdir(GH); sys.path.insert(0, GH)
from network.AEI_Net import AEI_Net
from arcface_model.iresnet import iresnet100
from utils.inference.core import model_inference
from utils.inference.image_processing import crop_face, get_final_image
from utils.inference.video_processing import get_target
from insightface_func.face_detect_crop_multi import Face_detect_crop

# 원 저장소 init_models 와 동일 구성 (검출 임계만 0.6 -> 0.2 로 완화)
app = Face_detect_crop(name='antelope', root='./insightface_func/models')
app.prepare(ctx_id=0, det_thresh=float(os.environ.get('GHOST_DET', '0.2')), det_size=(640, 640))

G = AEI_Net('unet', num_blocks=2, c_id=512)
G.eval(); G.load_state_dict(torch.load(os.environ.get('GHOST_G', 'weights/G_unet_2blocks.pth'), map_location='cpu'))
G = G.cuda().half()
netArc = iresnet100(fp16=False)
netArc.load_state_dict(torch.load('arcface_model/backbone.pth'))
netArc = netArc.cuda().eval()
sys.path.insert(0, RUN)
from ghost_handler_onnx import OnnxHandler
handler = OnnxHandler(os.environ.get('LMK_ONNX',
    '/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap/models/antelopev2/2d106det.onnx'))
print('[ghost] models loaded', flush=True)

n = 0; fail = []
for pid, src, tgt in PAIRS:
    outp = out_path(pid)
    if os.path.exists(outp): continue
    try:
        s = crop_face(cv2.imread(src), app, 224)[0][:, :, ::-1]
        full = cv2.imread(tgt)
        # 원 inference.py 와 동일: target_faces_paths 가 없으면 프레임에서 타겟 얼굴을 뽑는다
        target = get_target([full], app, 224)
        fin, crops, fulls, tfms = model_inference([full], [s], target, netArc, G, app,
                                                  False, similarity_th=0.15, crop_size=224, BS=1)
        res = get_final_image(fin, crops, fulls[0], tfms, handler)
        cv2.imwrite(outp, res); n += 1
    except Exception as e:
        fail.append(pid); print('FAIL', pid, repr(e)[:110], flush=True)
print(f'GHOST_PAIR_DONE {n} 실패={len(fail)}', flush=True)
