# -*- coding: utf-8 -*-
"""ICML 벤치마크 baseline 채점: ISM_clean / ISM_prot / CIDR + 비지각성(PSNR/SSIM/MSE).
CPU 전용 (GPU는 본 실험이 사용 중). 
실행: CUDA_VISIBLE_DEVICES="" /data2/cache/pipeline/envs/instantid_faceswap/bin/python score_baselines.py
"""
import os, glob, csv, cv2, numpy as np
from insightface.app import FaceAnalysis

ROOT = '/data2/deepfake/DeepFake_Prevention/Prevention/pdbench/baselines_out'
SRCD = '/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq'
IR   = '/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap'
METHODS = ['pgd', 'leat', 'disrupting', 'anti']

app = FaceAnalysis(name='antelopev2', root=IR, providers=['CPUExecutionProvider'])
app.prepare(ctx_id=-1, det_size=(640, 640)); app.det_model.det_thresh = 0.05

_cache = {}
def emb(p):
    if p in _cache: return _cache[p]
    im = cv2.imread(p); r = None
    if im is not None:
        f = app.get(im)
        if f: r = sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']
    _cache[p] = r; return r

def cos(a, b):
    return None if (a is None or b is None) else float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)))

def imperc(a, b):
    """원본 vs 보호본: MSE, PSNR, SSIM (둘 다 [0,1] float, 동일 크기로 맞춤)"""
    from skimage.metrics import structural_similarity as ssim
    A = cv2.imread(a).astype(np.float32)/255.; B = cv2.imread(b).astype(np.float32)/255.
    if A.shape != B.shape: A = cv2.resize(A, (B.shape[1], B.shape[0]), interpolation=cv2.INTER_AREA)
    mse = float(((A-B)**2).mean())
    psnr = float('inf') if mse == 0 else 10*np.log10(1.0/mse)
    return mse, psnr, float(ssim(A, B, channel_axis=2, data_range=1.0))

rows = []
ids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f'{ROOT}/clean/swap/*.png'))
print(f'clean swap {len(ids)}장 채점 시작', flush=True)
for sid in ids:
    src = f'{SRCD}/{sid}.png'
    ismc = cos(emb(f'{ROOT}/clean/swap/{sid}.png'), emb(src))
    for m in METHODS:
        sw, pr = f'{ROOT}/{m}/swap/{sid}.png', f'{ROOT}/{m}/protected/{sid}.png'
        if not (os.path.exists(sw) and os.path.exists(pr)): continue
        ismp = cos(emb(sw), emb(src))
        cidr = None
        if ismc is not None and ismp is not None and abs(1-ismp) > 1e-8:
            cidr = max(0.0, 1 - (1-ismc)/(1-ismp))
        mse, psnr, ss = imperc(src, pr)
        rows.append(dict(id=sid, method=m, ISM_clean=ismc, ISM_prot=ismp, CIDR=cidr,
                         MSE=mse, PSNR=psnr, SSIM=ss))

out = f'{ROOT}/scores.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['id','method','ISM_clean','ISM_prot','CIDR','MSE','PSNR','SSIM']); w.writeheader(); w.writerows(rows)

# 논문 Table 2 SimSwap 행 (CelebA-HQ, 비정렬 프로토콜)
PAPER = {'pgd': 0.4407, 'disrupting': 0.3820, 'anti': 0.2935, 'leat': 0.6139}
print(f'\n{len(rows)}행 -> {out}')
print(f'\n{"방법":<12}{"n":>5}{"ISM_clean":>11}{"ISM_prot":>10}{"CIDR":>8}{"논문CIDR":>10}{"PSNR":>8}{"SSIM":>7}')
print('-'*72)
for m in METHODS:
    R = [r for r in rows if r['method'] == m]
    eff = [r for r in R if r['CIDR'] is not None and r['ISM_clean'] is not None and r['ISM_clean'] >= 0.30]
    if not eff: print(f'{m:<12}{len(R):>5}  (유효 표본 없음)'); continue
    f = lambda k: np.mean([r[k] for r in eff])
    print(f'{m:<12}{len(eff):>5}{f("ISM_clean"):>11.4f}{f("ISM_prot"):>10.4f}{f("CIDR"):>8.4f}'
          f'{PAPER[m]:>10.4f}{f("PSNR"):>8.2f}{f("SSIM"):>7.4f}')
print('\n* 유효 표본 = ISM_clean >= 0.30 (깨끗한 스왑이 신원을 실제로 옮긴 경우만)')
print('* 논문CIDR = Baek et al. ICML 2026 Table 2, SimSwap/CelebA-HQ (비정렬 프로토콜)')
