# -*- coding: utf-8 -*-
"""통일 타겟의 크롭 여백 스윕 — 정렬얼굴(SimSwap용)과 전신(DiffSwap용) 사이 최적점 탐색.
얼굴 bbox 중심으로 배율 m의 정사각 크롭 -> 1024 리사이즈.
"""
import os, cv2, numpy as np
from insightface.app import FaceAnalysis

SRC = '/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/data/target.jpg'
OUT = '/data2/deepfake/target_candidates'
os.makedirs(OUT, exist_ok=True)
app = FaceAnalysis(name='antelopev2',
                   root='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap',
                   providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.05
img = cv2.imread(SRC); H, W = img.shape[:2]
f = sorted(app.get(img), key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
x0, y0, x1, y1 = f['bbox']
cx, cy = (x0+x1)/2, (y0+y1)/2
fs = max(x1-x0, y1-y0)
print(f'원본 {W}x{H}, 얼굴 bbox {fs:.0f}px (프레임의 {100*fs/max(W,H):.1f}%)')

for m in (1.5, 2.0, 2.5, 3.0, 4.0, 6.0):
    half = fs*m/2
    a, b = int(max(0, cx-half)), int(max(0, cy-half))
    c, d = int(min(W, cx+half)), int(min(H, cy+half))
    crop = img[b:d, a:c]
    if crop.size == 0: continue
    s = min(crop.shape[:2])
    yy = (crop.shape[0]-s)//2; xx = (crop.shape[1]-s)//2
    crop = crop[yy:yy+s, xx:xx+s]
    crop = cv2.resize(crop, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
    p = f'{OUT}/m{m:g}.png'
    cv2.imwrite(p, crop)
    print(f'  m={m:g}: 크롭 {s}px -> {p}')
