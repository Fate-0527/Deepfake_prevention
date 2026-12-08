# -*- coding: utf-8 -*-
# [복사본] 원본 swap_runners/prep_blendswap_pairs.py 에서 allowed_modules=["detection"] 만 추가.
# 출력은 검출 bbox·kps 만 쓰므로 인식·나이성별·랜드마크 모델은 결과에 영향이 없다(바이트 동일성 검증 후 사용).
"""BlendSwap 입력 스테이징: 소스 112 norm_crop, 타겟 256 리사이즈.
env: PAIRS_CSV, STAGE, [SRC_OVERRIDE_DIR]
"""
import os, sys, cv2
sys.path.insert(0, '/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners')
from pairs_util import load_pairs
from insightface.app import FaceAnalysis
from insightface.utils import face_align

STAGE = os.environ['STAGE']; os.makedirs(STAGE, exist_ok=True)
app = FaceAnalysis(name='antelopev2',
                   root='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap',
                   providers=['CPUExecutionProvider'], allowed_modules=['detection'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.02
n = 0
for pid, src, tgt in load_pairs():
    im = cv2.imread(src); f = app.get(im)
    if not f: print('NODET', pid, flush=True); continue
    f = sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    cv2.imwrite(f'{STAGE}/{pid}_src.png', face_align.norm_crop(im, landmark=f['kps'], image_size=112))
    t = cv2.imread(tgt)
    cv2.imwrite(f'{STAGE}/{pid}_tgt.png', cv2.resize(t, (256, 256), interpolation=cv2.INTER_AREA))
    n += 1
print(f'BS_STAGE_DONE {n}', flush=True)
