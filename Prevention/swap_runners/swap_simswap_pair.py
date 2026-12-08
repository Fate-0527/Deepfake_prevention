# -*- coding: utf-8 -*-
"""SimSwap 페어 러너 — PAIRS_CSV 기반 1:1 소스-타겟 페어링.
env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]
"""
import functools
import torch as _t; _t.load=functools.partial(_t.load, weights_only=False)
import sys, os, torch
RUNNERS = '/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners'
sys.path.insert(0, RUNNERS)
from pairs_util import load_pairs, out_path

PAIRS = load_pairs()                      # chdir 전에 읽어둔다

DFRAP = '/data2/deepfake/DeepFake_Prevention/Prevention/DF_RAP'
os.chdir(DFRAP); sys.path.insert(0, DFRAP); sys.path.insert(0, DFRAP + '/SimSwap')
sys.argv = ['x', '--isTrain', 'false', '--name', 'people', '--which_epoch', 'latest', '--crop_size', '224',
            '--Arc_path', 'SimSwap/arcface_model/arcface_checkpoint.tar',
            '--pic_a_path', 'x', '--pic_b_path', 'x', '--no_simswaplogo']
from PIL import Image
from torchvision import transforms
from utils.utils import Image2tensor, denorm
from SimSwap.options.test_options import TestOptions
from deepfakes import simswap_model, simswap_fake
from torchvision.utils import save_image

opt = TestOptions().parse(); simG = simswap_model(opt)
tf = transforms.Compose([transforms.ToTensor(), transforms.Resize([256, 256])])

n = 0
for pid, src, tgt in PAIRS:
    outp = out_path(pid)
    if os.path.exists(outp): continue
    img_att = tf(Image.open(tgt).convert('RGB'))[None].cuda()
    save_image(denorm(simswap_fake(img_att, Image2tensor(src).cuda(), simG)), outp)
    n += 1
    if n % 20 == 0: print('SS', n, flush=True)
print(f'SIMSWAP_PAIR_DONE {n}', flush=True)
