# -*- coding: utf-8 -*-
"""TAFIM 학습용 CelebA-HQ 분할 준비 (256x256).
벤치마크 소스(img00000001~img00000348)와 겹치지 않도록 index>=1000만 사용.
"""
import os, glob
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

SRC = '/data2/FaceDataset/CelebA_HQ/1024'
OUT = '/data2/deepfake/DeepFake_Prevention/Prevention/TAFIM/data/celebahq256'
R = 256
# (폴더명, 시작 index, 개수)
SPLITS = [('fs_train_src', 1000, 5000), ('fs_train_tgt', 6000, 5000),
          ('fs_val_src', 11000, 250), ('fs_val_tgt', 12000, 250),
          ('fs_test_src', 13000, 250), ('fs_test_tgt', 14000, 250)]

allf = sorted(glob.glob(f'{SRC}/*.jpeg'))
print('CelebA-HQ 전체:', len(allf))

def one(a):
    p, o = a
    if os.path.exists(o): return
    Image.open(p).convert('RGB').resize((R, R), Image.BICUBIC).save(o, quality=95)

for name, start, n in SPLITS:
    d = f'{OUT}/{name}'; os.makedirs(d, exist_ok=True)
    jobs = [(p, f'{d}/{os.path.basename(p)[:-5]}.jpg') for p in allf[start:start+n]]
    with ProcessPoolExecutor(16) as ex: list(ex.map(one, jobs))
    print(f'{name}: {len(os.listdir(d))}장  (index {start}~{start+n-1})')
