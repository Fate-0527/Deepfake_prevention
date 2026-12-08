# -*- coding: utf-8 -*-
"""exp256 baseline 보호본 생성: Initiative / Anti-Forgery (256 네이티브, PNG 입출력).
   DF-RAP 은 swap_runners/dfrap_batch.py 를 따로 쓴다(자체 기본 타깃 사용).

env:
  METHOD  : init | anti
  SRC_DIR : 소스 PNG 디렉터리 (256)
  OUT_DIR : 보호본 출력 디렉터리
  EPS     : init -> [-1,1] 스케일 섭동 배수 (0.05)
            anti -> Lab a·b 채널의 상한 (0.05). RGB L∞ 상한이 아니다 —
                    lab2rgb 변환을 거쳐 실측 RGB L∞ 는 11~14 로 나온다 (2026-11-02 확인)

원 저장소 코드는 수정하지 않는다. pdbench 의 래퍼 함수만 호출한다.
"""
import os, sys, glob, time
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# torch>=2.6 은 torch.load 의 weights_only 기본값이 True 라 SimSwap 의 arcface .tar
# (클래스 객체를 담은 체크포인트)를 열지 못한다. 원본 저장소를 고치지 않고 여기서만 되돌린다.
_orig_torch_load = torch.load
def _load_compat(*a, **k):
    k.setdefault("weights_only", False)
    return _orig_torch_load(*a, **k)
torch.load = _load_compat

R = '/data2/deepfake/DeepFake_Prevention/Prevention/pdbench'
ID = '/data2/deepfake/DeepFake_Prevention/Prevention/InitiativeDefense'
os.chdir(R)
sys.path.insert(0, R)
sys.path.insert(0, ID)
from utils.utils import load_wrapper, load_image, run_anti_attack   # noqa: E402

METHOD = os.environ['METHOD']
SRC_DIR = os.environ['SRC_DIR']
OUT_DIR = os.environ['OUT_DIR']
EPS = float(os.environ.get('EPS', '0.05'))
dev = 'cuda'
os.makedirs(OUT_DIR, exist_ok=True)

srcs = sorted(glob.glob(f'{SRC_DIR}/*.png'))
_u = '[-1,1] 스케일, 화소 기준 %.1f/255' % (EPS/2*255) if METHOD == 'init' else 'Lab a·b 상한 (RGB L∞ 상한 아님)'
print(f'[{METHOD}] 소스 {len(srcs)}장, eps={EPS} ({_u})', flush=True)

if METHOD == 'init':
    from model import Attackmodel
    PG = Attackmodel()
    PG.load_state_dict(torch.load(f'{ID}/checkpoints/30000-PG-005.ckpt', map_location='cpu'))
    PG.to(dev).eval()
    def protect(x):
        with torch.no_grad():
            return torch.clamp(x + PG(x) * EPS, -1, 1)
elif METHOD == 'anti':
    wrap, cfg = load_wrapper('simswap', device=dev)
    tgt, _ = load_image(f'{R}/datasets/CelebAHQ/target/target.png', dev)
    wrap.set_target(tgt)
    def protect(x):
        adv = run_anti_attack(wrap, x, target_tensor=tgt, config=cfg, epsilon=EPS, lr=1e-4, steps=200)
        adv = adv[0] if isinstance(adv, (tuple, list)) else adv
        return adv.detach()
else:
    raise SystemExit(f'알 수 없는 METHOD: {METHOD}')

t0 = time.time()
n = 0
linf = []
pbar = tqdm(srcs, desc=f'{METHOD}', unit='img', dynamic_ncols=True, mininterval=2.0)
for p in pbar:
    sid = os.path.splitext(os.path.basename(p))[0]
    outp = f'{OUT_DIR}/{sid}.png'
    if os.path.exists(outp):
        continue
    x, _ = load_image(p, dev)                       # 256, [-1,1]
    adv = protect(x)
    arr = ((adv[0].permute(1, 2, 0).cpu().numpy() + 1) / 2 * 255).round().clip(0, 255).astype('uint8')
    Image.fromarray(arr).save(outp)                 # PNG 무손실 저장
    a = np.asarray(Image.open(p).convert('RGB'), np.float32)
    linf.append(float(np.abs(a - arr.astype(np.float32)).max()))
    n += 1
    pbar.set_postfix(done=n, Linf=f'{linf[-1]:.0f}')

if linf:
    dt = time.time() - t0
    print(f'[{METHOD}] 완료 {n}장 | Linf 평균 {np.mean(linf):.1f} 최대 {np.max(linf):.0f} '
          f'| 설정 예산 {EPS/2*255:.1f} | {dt:.0f}s ({dt/60:.1f}분, 장당 {dt/n:.2f}s)', flush=True)
print(f'PROT_{METHOD.upper()}_DONE {len(glob.glob(f"{OUT_DIR}/*.png"))}장', flush=True)
