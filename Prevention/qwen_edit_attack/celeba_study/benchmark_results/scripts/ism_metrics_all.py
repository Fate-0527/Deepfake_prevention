# -*- coding: utf-8 -*-
"""합성지표 (ISM/CIDR): ArcFace(antelopev2) 소스얼굴 vs 스왑출력 얼굴 코사인.
기준 얼굴은 항상 clean1024 소스 (방어 무관 동일 신원 참조).
per-image 값도 저장 -> 보호율/표준편차/부트스트랩 가능.
Run: <instantid_faceswap python> ism_metrics_all.py
"""
import numpy as np, cv2, glob, os, json
from insightface.app import FaceAnalysis

E  = '/tmp/exp'
CS = '/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study'
MODELS = ['simswap', 'instantid', 'qwen']
SETS   = ['clean1024', 'clean512', 'prot_vaeonly', 'prot_ens_noeot', 'prot_ours',
          'prot_dfrap', 'prot_faceshield']
# 본실험에서 이미 만들어 둔 스왑 재사용 (동일 타깃/프롬프트/seed/BFS v5)
OVERRIDE = {('qwen','clean1024')   : f'{CS}/swaps_celebahq_clean',
            ('qwen','prot_vaeonly'): f'{CS}/swaps_celebahq_prot_t010'}

app = FaceAnalysis(name='antelopev2',
                   root='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap',
                   providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.05

def emb(p):
    im = cv2.imread(p)
    if im is None: return None
    f = app.get(im)
    if not f: return None
    return sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']

def cos(a, b):
    return None if a is None or b is None else float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

IDS  = [os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{E}/clean1024/*.png'))]
refs = {i: emb(f'{E}/clean1024/{i}.png') for i in IDS}
print(f'refs: {sum(v is not None for v in refs.values())}/{len(IDS)}', flush=True)

out = {}
for m in MODELS:
    out[m] = {}
    for s in SETS:
        d = OVERRIDE.get((m, s), f'{E}/swap_{m}/{s}')
        if not os.path.isdir(d): continue
        per, miss = {}, 0
        for i in IDS:
            p = f'{d}/{i}.png'
            if not os.path.exists(p): miss += 1; continue
            c = cos(refs[i], emb(p))
            if c is None: miss += 1
            else: per[i] = c
        if not per: continue
        v = np.array(list(per.values()))
        out[m][s] = {'ism_mean': float(v.mean()), 'ism_std': float(v.std()),
                     'n': len(v), 'missing': miss,
                     'prot_rate': float((v < 0.30).mean()), 'per_image': per}
        print(f'{m:10s} {s:16s} n={len(v):2d} ISM {v.mean():+.4f} ± {v.std():.4f} '
              f'(<0.30: {100*(v<0.30).mean():.0f}%)', flush=True)

json.dump(out, open(f'{E}/ism_all.json', 'w'), indent=1)
print('-> /tmp/exp/ism_all.json')
