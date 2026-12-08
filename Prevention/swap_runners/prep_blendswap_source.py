# -*- coding: utf-8 -*-
"""BlendSwap 입력 전처리.
README 규격: source = InsightFace norm_crop 112 / target = FFHQ 정렬 256.
"""
import os, glob, cv2, numpy as np
from insightface.app import FaceAnalysis
from insightface.utils import face_align

ROOT = '/data2/deepfake/DeepFake_Prevention/Prevention'
SRC  = f'{ROOT}/qwen_edit_attack/celeba_study/sources_celebahq'
OUTS = '/data2/deepfake/blendswap_inputs/source112'
TGT  = f'{ROOT}/qwen_edit_attack/data/target.jpg'
OUTT = f'{ROOT}/qwen_edit_attack/data/target_ffhq256.png'
PRED = f'{ROOT}/no_prompt_image_edit/DiffSwap/checkpoints/shape_predictor_68_face_landmarks.dat'

# --- 1) source: InsightFace norm_crop 112 ---
app = FaceAnalysis(name='antelopev2', root=f'{ROOT}/InstantID-faceswap', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.05
os.makedirs(OUTS, exist_ok=True)
n = 0; miss = []
for p in sorted(glob.glob(f'{SRC}/*.png')):
    sid = os.path.basename(p)[:-4]
    o = f'{OUTS}/{sid}.png'
    if os.path.exists(o): n += 1; continue
    img = cv2.imread(p); f = app.get(img)
    if not f: miss.append(sid); continue
    f = sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    cv2.imwrite(o, face_align.norm_crop(img, landmark=f['kps'], image_size=112)); n += 1
print(f'source112: {n}장  미검출 {len(miss)}건 {miss[:5]}', flush=True)

