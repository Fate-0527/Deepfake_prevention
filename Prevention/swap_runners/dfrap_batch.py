# -*- coding: utf-8 -*-
"""DF-RAP 보호 배치 러너 — SimSwap을 1회만 로드하고 CSV의 소스 전부 처리.
원 구현(df_rap_protect.py)의 메커니즘을 그대로 유지: 자체 기본 타겟, epsilon=0.05.
env: PAIRS_CSV, OUT
"""
import sys, os, csv, torch, time

# torch>=2.6 은 torch.load 의 weights_only 기본값이 True 라 SimSwap 의 arcface .tar
# (클래스 객체를 담은 체크포인트)를 열지 못한다. 원본 저장소를 고치지 않고
# 이 래퍼에서만 예전 기본값으로 되돌린다.
_orig_torch_load = torch.load
def _load_compat(*a, **k):
    k.setdefault("weights_only", False)
    return _orig_torch_load(*a, **k)
torch.load = _load_compat
RUNNERS = '/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners'
sys.path.insert(0, RUNNERS)
from pairs_util import load_pairs
PAIRS = load_pairs()

DFRAP = '/data2/deepfake/DeepFake_Prevention/Prevention/DF_RAP'
os.chdir(DFRAP); sys.path.insert(0, DFRAP); sys.path.insert(0, os.path.join(DFRAP, 'SimSwap'))
sys.argv = ['x','--isTrain','false','--name','people','--which_epoch','latest','--crop_size','224',
            '--Arc_path','SimSwap/arcface_model/arcface_checkpoint.tar',
            '--pic_a_path','x','--pic_b_path','x','--no_simswaplogo']
from utils.utils import Image2tensor, denorm
from SimSwap.options.test_options import TestOptions
from deepfakes import simswap_model, processorg_simswap
from attack import adv_attack
from torchvision.utils import save_image

device = 'cuda'
opt = TestOptions().parse()
simG = simswap_model(opt)
img_att = processorg_simswap()[0]          # 원 구현의 기본 타겟 유지
OUT = os.environ['OUT']; os.makedirs(OUT, exist_ok=True)

t0 = time.time(); n = 0; fail = []
for pid, src, tgt in PAIRS:
    outp = f'{OUT}/{pid}.png'
    if os.path.exists(outp): continue
    try:
        ori = Image2tensor(src).to(device)
        prot = adv_attack(ori, img_att=img_att, model=simG, device=device, faketype='simswap',
                          ComG=None, ComG_woj=None, comgan=False, epsilon=0.05)
        save_image(denorm(prot), outp)
        n += 1
        if n % 20 == 0: print('DFRAP', n, f'{time.time()-t0:.0f}s', flush=True)
    except Exception as e:
        fail.append(pid); print('FAIL', pid, repr(e)[:100], flush=True)
print(f'DFRAP_BATCH_DONE {n} 실패={len(fail)} {fail if fail else ""} {time.time()-t0:.0f}s', flush=True)
