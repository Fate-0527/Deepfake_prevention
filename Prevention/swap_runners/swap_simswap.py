# -*- coding: utf-8 -*-
"""SimSwap headswap 러너 — 타겟을 TARGET 환경변수로 지정(통일 타겟 지원).
env: SRC_DIR, OUT, TARGET
"""
import sys, os, glob, torch
DFRAP = '/data2/deepfake/DeepFake_Prevention/Prevention/DF_RAP'
os.chdir(DFRAP); sys.path.insert(0, DFRAP); sys.path.insert(0, DFRAP + '/SimSwap')
sys.argv = ['x', '--isTrain', 'false', '--name', 'people', '--which_epoch', 'latest', '--crop_size', '224',
            '--Arc_path', 'SimSwap/arcface_model/arcface_checkpoint.tar',
            '--pic_a_path', 'x', '--pic_b_path', 'x', '--no_simswaplogo']
import torch, functools
torch.load = functools.partial(torch.load, weights_only=False)  # torch>=2.6 호환(arcface .tar)
from PIL import Image
from torchvision import transforms
from utils.utils import Image2tensor, denorm
from SimSwap.options.test_options import TestOptions
from deepfakes import simswap_model, simswap_fake
from torchvision.utils import save_image

opt = TestOptions().parse(); simG = simswap_model(opt)
TARGET = os.environ['TARGET']
# processorg_simswap()과 동일한 전처리: ToTensor + Resize(256)
tf = transforms.Compose([transforms.ToTensor(), transforms.Resize([256, 256])])
img_att = tf(Image.open(TARGET).convert('RGB'))[None].cuda()
print(f'[simswap] target={TARGET} -> {tuple(img_att.shape)}', flush=True)

SRC_DIR, OUT = os.environ['SRC_DIR'], os.environ['OUT']
os.makedirs(OUT, exist_ok=True)
for p in sorted(glob.glob(SRC_DIR + '/*.png')):
    sid = os.path.splitext(os.path.basename(p))[0]; outp = f'{OUT}/{sid}.png'
    if os.path.exists(outp): continue
    save_image(denorm(simswap_fake(img_att, Image2tensor(p).cuda(), simG)), outp)
    print('SS', sid, flush=True)
print('SIMSWAP_BATCH_DONE', flush=True)
