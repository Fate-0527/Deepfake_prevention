# [t200 사본] 원본 exp256/prot_cmua256.py — 대상 목록을 IDS_FILE 로 받는 것만 다르다(섭동·저장 방식 동일).
# -*- coding: utf-8 -*-
"""[B] CMUA-Watermark 256 보호본 — pdbench/run_cmua.py 와 같은 방식(공식 범용 섭동을 256 소스에 그대로 더함).
pdbench load_image(256, [-1,1]) → clamp(x + pert, -1, 1) → torchvision save_image. 256 이라 리샘플 없음.
출력: prot/celeba/cmua/<pid>.png (정본 200장)
"""
import os, sys, csv, torch, numpy as np
from PIL import Image
R = '/data2/deepfake/DeepFake_Prevention/Prevention/pdbench'
os.chdir(R); sys.path.insert(0, R)
from utils.utils import load_image
from torchvision.utils import save_image
E = '/data2/deepfake/exp256'; OUT = os.environ.get('OUT_DIR', f'{E}/prot/celeba/cmua'); os.makedirs(OUT, exist_ok=True)
pert = torch.load('/data2/deepfake/DeepFake_Prevention/Prevention/CMUA/unpacked/CMUA/perturbation.pt', map_location='cpu')
if not torch.is_tensor(pert): pert = list(pert.values())[0]
if pert.dim() == 3: pert = pert.unsqueeze(0)
print(f'워터마크 {tuple(pert.shape)}  L_inf={pert.abs().max().item()*127.5:.1f}/255', flush=True)
ids = [l.strip() for l in open(os.environ['IDS_FILE']) if l.strip()]          # [t200 사본] 목록만 바꿈
for _i in ids: assert not os.path.exists(f'{OUT}/{_i}.png'), f'이미 있음(덮어쓰기 거부): {_i}'
linf = []
for i in ids:
    x, _ = load_image(f'{E}/src256/celeba/{i}.png', 'cpu')
    with torch.no_grad():
        save_image((torch.clamp(x + pert, -1, 1) + 1) / 2, f'{OUT}/{i}.png')
    a = np.asarray(Image.open(f'{E}/src256/celeba/{i}.png').convert('RGB')).astype(int)
    b = np.asarray(Image.open(f'{OUT}/{i}.png').convert('RGB')).astype(int)
    linf.append(np.abs(a - b).max())
print(f'CMUA256_DONE {len(ids)}장  L∞ 최대 {max(linf)} 중앙 {int(np.median(linf))}', flush=True)
