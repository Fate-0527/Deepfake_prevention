# -*- coding: utf-8 -*-
"""통일 타겟(target.jpg)의 정렬 얼굴 크롭 생성.
SimSwap/DiffFace처럼 자체 검출 없이 리사이즈만 하는 모델용.
ArcFace 5점 유사변환(insightface norm_crop) 사용 — 필드 표준.
"""
import cv2, os
from insightface.app import FaceAnalysis
from insightface.utils import face_align

SRC = '/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/data/target.jpg'
OUT = '/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/data'
app = FaceAnalysis(name='antelopev2',
                   root='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap',
                   providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.05
img = cv2.imread(SRC)
faces = app.get(img)
f = sorted(faces, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
for size in (256, 224):
    crop = face_align.norm_crop(img, landmark=f['kps'], image_size=size)
    p = f'{OUT}/target_align{size}.png'
    cv2.imwrite(p, crop); print(f'saved {p}  {crop.shape}')
