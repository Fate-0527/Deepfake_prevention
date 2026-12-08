# -*- coding: utf-8 -*-
"""SimSwap/GHOST 계열 자체 크롭(Face_detect_crop + crop_face)으로 통일 타겟 크롭 생성."""
import os, sys, cv2
G_ROOT = '/data2/deepfake/DeepFake_Prevention/Prevention/Ghost'
os.chdir(G_ROOT); sys.path.insert(0, G_ROOT)
from insightface_func.face_detect_crop_multi import Face_detect_crop
from utils.inference.image_processing import crop_face

TGT = '/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/data/target.jpg'
OUT = '/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/data'
app = Face_detect_crop(name='antelope', root='./insightface_func/models')
app.prepare(ctx_id=0, det_thresh=0.3, det_size=(640, 640))
img = cv2.imread(TGT)
for size in (224, 256):
    c = crop_face(img, app, size)[0]
    p = f'{OUT}/target_ssrop{size}.png'
    cv2.imwrite(p, c); print(f'saved {p} {c.shape}')
