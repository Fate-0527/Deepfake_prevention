# -*- coding: utf-8 -*-
"""TAFIM 보호본 생성 — 학습된 섭동 생성망으로 소스 이미지를 보호.
env: SRC_DIR, OUT, CKPT, RES(생성 해상도, 기본 256=학습해상도)
"""
import os, sys, glob, time, torch, numpy as np
from PIL import Image
import torch.nn.functional as F
T_ROOT = '/data2/deepfake/DeepFake_Prevention/Prevention/TAFIM'
os.chdir(T_ROOT); sys.path.insert(0, T_ROOT)
from model_archs.protection_net.networks import define_G as GenPix2Pix
from configs.attack_config import no_dropout, init_type, init_gain, ngf, net_noise, norm

SRC_DIR, OUT = os.environ['SRC_DIR'], os.environ['OUT']
CKPT = os.environ.get('CKPT', f'{T_ROOT}/attack_results/SimSwap/unet_64/simswap_protection_unet_64_10perturb_id.pth')
RES = int(os.environ.get('RES', '256'))
os.makedirs(OUT, exist_ok=True)
dev = 'cuda'

st = torch.load(CKPT, map_location='cpu')
net = GenPix2Pix(6, 3, ngf, net_noise, norm, not no_dropout, init_type, init_gain).to(dev)
net.load_state_dict(st['protection_net']); net.eval()
gn = st['global_noise'].to(dev)
if gn.dim() == 3: gn = gn.unsqueeze(0)
print(f'[tafim] ckpt={os.path.basename(CKPT)} perturb_wt={st.get("perturb_wt")} global_noise={tuple(gn.shape)} RES={RES}', flush=True)

t0 = time.time(); n = 0
for p in sorted(glob.glob(SRC_DIR + '/*.png')):
    sid = os.path.splitext(os.path.basename(p))[0]; outp = f'{OUT}/{sid}.png'
    if os.path.exists(outp): continue
    im = Image.open(p).convert('RGB'); W, H = im.size
    x = torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
    xs = F.interpolate(x, size=(RES, RES), mode='bilinear', align_corners=False)
    g = F.interpolate(gn, size=(RES, RES), mode='bilinear', align_corners=False) if gn.shape[-1] != RES else gn
    with torch.no_grad():
        d = net(torch.cat((xs, g), 1))                      # 섭동
        d = F.interpolate(d, size=(H, W), mode='bilinear', align_corners=False)   # 원해상도로 복원
        adv = (x + d).clamp(0, 1)
    Image.fromarray((adv[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(outp)
    n += 1
print(f'TAFIM_PROTECT_DONE {n}장 총 {time.time()-t0:.0f}s', flush=True)
