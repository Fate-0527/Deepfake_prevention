# -*- coding: utf-8 -*-
"""단일 인코더 절제 채점 — 예산 정합 상태에서 어느 인코더가 가장 넓게 막는가.

ISM  = cos( ArcFace(swap 출력), ArcFace(원본 소스) )        낮을수록 방어
CIDR = 1 - (1 - ISM_clean) / (1 - ISM_prot),  0 으로 클립   높을수록 방어

조건: E_IRSE / E_G360 / E_R50 (각 1항) + NOG360 / NOIRSE (2항)
전부 무제약 CW, common17. E_IRSE 는 2026-09-07 재생성분(구 09-02 판본은 max(glintr100,IRSE) 2항이라 무효).
"""
import csv
import json
import os
import sys

import cv2
import numpy as np
from insightface.app import FaceAnalysis

IR = '/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap'
TAU = '/data2/deepfake/tauswap'
CLEAN = '/data2/deepfake/clean_swaps_m15'
SRC = '/tmp/idonly20/src'
IDS = [l.strip() for l in open('/tmp/common17.txt') if l.strip()]
CONDS = ['E_IRSE', 'E_G360', 'E_R50', 'NOG360', 'NOIRSE', 'NOR50']
MODELS = ['simswap', 'diffface', 'diffswap', 'faceadapter',
          'inswapper', 'ipadapter', 'blendswap', 'instantid', 'klein4b', 'qwen2511']
OWNER = {'simswap': 'IRSE', 'diffface': 'IRSE', 'diffswap': 'g360', 'faceadapter': 'g360',
         'inswapper': 'r50', 'ipadapter': 'r50', 'blendswap': '전이', 'instantid': '전이',
         'klein4b': 'VAE(예산대조군)', 'qwen2511': 'VAE(예산대조군)'}

app = FaceAnalysis(name='antelopev2', root=IR,
                   providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))
app.det_model.det_thresh = 0.05

_cache = {}


def emb(path):
    if path in _cache:
        return _cache[path]
    v = None
    im = cv2.imread(path)
    if im is not None:
        fs = app.get(im)
        if fs:
            f = sorted(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))[-1]
            v = f.normed_embedding
    _cache[path] = v
    return v


def cos(a, b):
    if a is None or b is None:
        return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def ism(swap_dir, sid):
    """cos( swap 출력, 원본 소스 )"""
    s = emb(f'{swap_dir}/{sid}.png')
    r = emb(f'{SRC}/{sid}.png')
    return cos(s, r)


rows = []
for model in MODELS:
    clean_vals = [ism(f'{CLEAN}/{model}', i) for i in IDS]
    clean_vals = [v for v in clean_vals if v is not None]
    if not clean_vals:
        print(f'  !! {model}: clean 기준선 없음, 건너뜀', flush=True)
        continue
    ism_clean = float(np.mean(clean_vals))

    rec = {'model': model, 'owner': OWNER[model], 'ISM_clean': round(ism_clean, 4),
           'n_clean': len(clean_vals)}
    for c in CONDS:
        d = f'{TAU}/{model}_{c}'
        if not os.path.isdir(d):
            rec[f'{c}_ISM'] = rec[f'{c}_CIDR'] = rec[f'{c}_n'] = None
            continue
        vals, miss = [], 0
        for i in IDS:
            v = ism(d, i)
            (vals.append(v) if v is not None else miss)
            if v is None:
                miss += 1
        if not vals:
            rec[f'{c}_ISM'] = rec[f'{c}_CIDR'] = None
            rec[f'{c}_n'] = 0
            continue
        ism_p = float(np.mean(vals))
        cidr = max(0.0, 1.0 - (1.0 - ism_clean) / (1.0 - ism_p)) if ism_p < 1.0 else 0.0
        rec[f'{c}_ISM'] = round(ism_p, 4)
        rec[f'{c}_CIDR'] = round(cidr, 4)
        rec[f'{c}_n'] = len(vals)
    rows.append(rec)
    line = f"{model:13s} [{OWNER[model]:14s}] clean {ism_clean:.3f} | " + \
           "  ".join(f"{c.replace('E_','')}: {rec.get(f'{c}_CIDR')}" for c in CONDS)
    print(line, flush=True)

out = '/data2/deepfake/fsbench/results/table_encoder_ablation.csv'
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# 평균 (예산 대조군인 VAE 2종은 ArcFace 항의 영향을 받지 않으므로 별도 집계)
print('\n== 평균 CIDR ==', flush=True)
arc_models = [r for r in rows if not r['owner'].startswith('VAE')]
vae_models = [r for r in rows if r['owner'].startswith('VAE')]
for label, group in [('ArcFace 경로 8모델', arc_models), ('VAE 예산대조군 2모델', vae_models)]:
    if not group:
        continue
    s = f'{label:22s}'
    for c in CONDS:
        v = [r[f'{c}_CIDR'] for r in group if r.get(f'{c}_CIDR') is not None]
        s += f"  {c.replace('E_',''):>7s}={np.mean(v):.3f}" if v else f"  {c}=—"
    print(s, flush=True)
print(f'\n저장: {out}', flush=True)
print('SCORE_DONE', flush=True)
