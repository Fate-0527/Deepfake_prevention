# -*- coding: utf-8 -*-
"""GHOST headswap 배치 러너 — 모델 1회 로드 후 소스 전체 순회.
GHOST는 자체 얼굴 검출/크롭(Face_detect_crop)을 하므로 전신 타겟도 그대로 사용 가능.
env: SRC_DIR, OUT, TARGET
"""
import os, sys, glob, time, cv2, torch
G_ROOT = '/data2/deepfake/DeepFake_Prevention/Prevention/Ghost'
os.chdir(G_ROOT); sys.path.insert(0, G_ROOT)

from utils.inference.image_processing import crop_face, get_final_image
from utils.inference.core import model_inference
from network.AEI_Net import AEI_Net
from coordinate_reg.image_infer import Handler
from insightface_func.face_detect_crop_multi import Face_detect_crop
from arcface_model.iresnet import iresnet100

CROP, BS = 224, 40
SRC_DIR, OUT, TARGET = os.environ['SRC_DIR'], os.environ['OUT'], os.environ['TARGET']
os.makedirs(OUT, exist_ok=True)

app = Face_detect_crop(name='antelope', root='./insightface_func/models')
app.prepare(ctx_id=0, det_thresh=float(os.environ.get('DET_THRESH','0.3')), det_size=(640, 640))
G = AEI_Net('unet', num_blocks=2, c_id=512); G.eval()
G.load_state_dict(torch.load('weights/G_unet_2blocks.pth', map_location='cpu'))
G = G.cuda().half()
netArc = iresnet100(fp16=False); netArc.load_state_dict(torch.load('arcface_model/backbone.pth'))
netArc = netArc.cuda().eval()
handler = Handler('./coordinate_reg/model/2d106det', 0, ctx_id=int(os.environ.get('HANDLER_CTX','-1')), det_size=640)

target_full = cv2.imread(TARGET)
full_frames = [target_full]
target = crop_face(target_full, app, CROP)[:1]     # 타겟 얼굴 크롭
print(f'[ghost] target={TARGET} faces={len(target)}', flush=True)

t0 = time.time(); n = 0
for p in sorted(glob.glob(SRC_DIR + '/*.png')):
    sid = os.path.splitext(os.path.basename(p))[0]; outp = f'{OUT}/{sid}.png'
    if os.path.exists(outp): continue
    img = cv2.imread(p)
    try:
        src = [crop_face(img, app, CROP)[0][:, :, ::-1]]
    except (TypeError, IndexError):
        print('NODET', sid, flush=True); continue
    ff, cf, fu, tfm = model_inference(full_frames, src, target, netArc, G, app,
                                      True, similarity_th=0.15, crop_size=CROP, BS=BS)
    cv2.imwrite(outp, get_final_image(ff, cf, fu[0], tfm, handler))
    n += 1
    if n % 20 == 0: print(f'GH {sid}  {n}장  {(time.time()-t0)/n:.1f}s/장', flush=True)
print(f'GHOST_BATCH_DONE  {n}장  총 {time.time()-t0:.0f}s', flush=True)
