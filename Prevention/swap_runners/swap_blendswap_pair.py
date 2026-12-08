# -*- coding: utf-8 -*-
"""BlendSwap 페어 러너. env: STAGE, OUT"""
import os, sys, glob, time, torch, numpy as np
from PIL import Image
from torchvision import transforms
STAGE, OUT = os.environ['STAGE'], os.environ['OUT']
os.makedirs(OUT, exist_ok=True)
B_ROOT = '/data2/deepfake/DeepFake_Prevention/Prevention/BlendFace/swapping'
os.chdir(B_ROOT); sys.path.insert(0, B_ROOT)
from blendswap import BlendSwap
W = '/data2/deepfake/DeepFake_Prevention/Prevention/BlendFace/checkpoints/blendswap.pth'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model = BlendSwap(); model.load_state_dict(torch.load(W, map_location='cpu')); model.eval().to(dev)
tt = transforms.ToTensor()
t0 = time.time(); n = 0
for sp in sorted(glob.glob(f'{STAGE}/*_src.png')):
    pid = os.path.basename(sp)[:-8]
    outp = f'{OUT}/{pid}.png'
    if os.path.exists(outp): continue
    src = tt(Image.open(sp).convert('RGB')).unsqueeze(0).to(dev)
    tgt = tt(Image.open(f'{STAGE}/{pid}_tgt.png').convert('RGB')).unsqueeze(0).to(dev)
    with torch.no_grad(): o = model(tgt, src)
    Image.fromarray((o.permute(0, 2, 3, 1)[0].cpu().numpy() * 255).astype(np.uint8)).save(outp); n += 1
print(f'BLENDSWAP_PAIR_DONE {n} {time.time()-t0:.0f}s', flush=True)
