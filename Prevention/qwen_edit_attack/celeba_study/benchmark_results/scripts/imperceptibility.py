# -*- coding: utf-8 -*-
"""은닉성 4지표 (원본 vs 보호본): MSE / LPIPS / SSIM / PSNR.
각 방어는 자기 네이티브 해상도의 clean을 기준으로 비교한다 (다운샘플이 섭동을 씻어내므로).
Run: <protect_image python> imperceptibility.py
"""
import numpy as np, glob, os, json, torch, lpips
from PIL import Image
from skimage.metrics import structural_similarity as ssim

E = '/tmp/exp'
# 보호본 세트 -> 기준 clean 세트
SETS = {
    'prot_vaeonly'    : 'clean1024',   # 실험1: VAE-only
    'prot_ens_noeot'  : 'clean1024',   # 실험2: +netArc (GAN 타겟)
    'prot_ours'       : 'clean1024',   # 실험3: +netArc +EOT (GAN+Diff 타겟)
    'prot_dfrap'      : 'clean1024',
    'prot_faceshield' : 'clean512',
}
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
loss_fn = lpips.LPIPS(net='alex').to(DEV)

def load(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float64) / 255.

out = {}
for s, base in SETS.items():
    d = f'{E}/{s}'
    if not os.path.isdir(d):
        print(f'{s:18s} SKIP (없음)', flush=True); continue
    ids = [os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{E}/{base}/*.png'))]
    ms, ps, ss, lp = [], [], [], []
    for i in ids:
        pa, pb = f'{E}/{base}/{i}.png', f'{d}/{i}.png'
        if not (os.path.exists(pa) and os.path.exists(pb)): continue
        a, b = load(pa), load(pb)
        if a.shape != b.shape: continue
        mse = float(((a - b) ** 2).mean())
        ms.append(mse)
        ps.append(10 * np.log10(1.0 / mse) if mse > 0 else 99.0)
        ss.append(float(ssim(a, b, channel_axis=2, data_range=1.0)))
        with torch.no_grad():
            ta = torch.from_numpy(a).permute(2,0,1)[None].float().to(DEV) * 2 - 1
            tb = torch.from_numpy(b).permute(2,0,1)[None].float().to(DEV) * 2 - 1
            lp.append(float(loss_fn(ta, tb).item()))
    if not ms: continue
    out[s] = {'res': '1024' if base == 'clean1024' else '512', 'n': len(ms),
              'MSE': float(np.mean(ms)), 'LPIPS': float(np.mean(lp)),
              'SSIM': float(np.mean(ss)), 'PSNR': float(np.mean(ps)),
              'MSE_std': float(np.std(ms)), 'LPIPS_std': float(np.std(lp)),
              'SSIM_std': float(np.std(ss)), 'PSNR_std': float(np.std(ps))}
    print(f"{s:18s} n={out[s]['n']:2d} @{out[s]['res']:>4s}  "
          f"MSE {out[s]['MSE']:.6f}  LPIPS {out[s]['LPIPS']:.4f}  "
          f"SSIM {out[s]['SSIM']:.4f}  PSNR {out[s]['PSNR']:.2f}", flush=True)

json.dump(out, open(f'{E}/imperceptibility.json', 'w'), indent=1)
print('-> /tmp/exp/imperceptibility.json')
