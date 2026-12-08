# -*- coding: utf-8 -*-
"""BlendSwap 배치 러너 (AEI-Net + BlendFace, ICCV 2023).
규격: source 112 (InsightFace norm_crop) / target 256 (FFHQ 정렬) — README 준수.
env: SRC_DIR(112 크롭), OUT, TARGET(FFHQ 256)
"""
import os, sys, glob, time, torch, numpy as np
from PIL import Image
from torchvision import transforms
B_ROOT = '/data2/deepfake/DeepFake_Prevention/Prevention/BlendFace/swapping'
os.chdir(B_ROOT); sys.path.insert(0, B_ROOT)
from blendswap import BlendSwap

SRC_DIR, OUT, TARGET = os.environ['SRC_DIR'], os.environ['OUT'], os.environ['TARGET']
W = os.environ.get('WEIGHT', '/data2/deepfake/DeepFake_Prevention/Prevention/BlendFace/checkpoints/blendswap.pth')
os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model = BlendSwap(); model.load_state_dict(torch.load(W, map_location='cpu'))
model.eval().to(dev)
tgt = transforms.ToTensor()(Image.open(TARGET).convert('RGB')).unsqueeze(0).to(dev)
print(f'[blendswap] target={TARGET} {tuple(tgt.shape)}', flush=True)

t0 = time.time(); n = 0
for p in sorted(glob.glob(SRC_DIR + '/*.png')):
    sid = os.path.splitext(os.path.basename(p))[0]; outp = f'{OUT}/{sid}.png'
    if os.path.exists(outp): continue
    src = transforms.ToTensor()(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    with torch.no_grad():
        o = model(tgt, src)
    Image.fromarray((o.permute(0, 2, 3, 1)[0].cpu().numpy() * 255).astype(np.uint8)).save(outp)
    n += 1
print(f'BLENDSWAP_BATCH_DONE {n}장 총 {time.time()-t0:.0f}s', flush=True)
