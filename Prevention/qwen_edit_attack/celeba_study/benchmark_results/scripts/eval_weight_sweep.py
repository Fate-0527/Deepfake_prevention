# -*- coding: utf-8 -*-
"""Weight-sweep evaluation: imperceptibility (MSE/PSNR/SSIM/L2/Linf) + achieved margins (s_vae/s_arc)
for each lambda_v : lambda_a setting. Swap-based ISM/CIDR is added separately by eval_sweep_ism.py.
"""
import numpy as np, glob, os, json, torch, lpips
from PIL import Image
from skimage.metrics import structural_similarity as ssim

_LP = lpips.LPIPS(net='alex')

def lpips_d(x, xa):
    t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None]
    with torch.no_grad():
        return float(_LP(t(x) * 2 - 1, t(xa) * 2 - 1))

CLEAN = '/tmp/exp/clean1024'
# 앙상블 후보 = 두 항 모두 non-zero. (1:0 / 0:1 은 어블레이션 근거용, 후보 아님)
SETTINGS = [
    ('[abl] VAE only 1:0',   '/tmp/exp/sweep_v1a0'),
    ('1 : 0.25',             '/tmp/exp/sweep_v1a025'),
    ('1 : 0.5',              '/tmp/exp/sweep_v1a05'),
    ('1 : 1  (balanced)',    '/tmp/exp/prot_2term'),
    ('0.5 : 1',              '/tmp/exp/sweep_v05a1'),
    ('0.25 : 1',             '/tmp/exp/sweep_v025a1'),
    ('[abl] ArcFace only 0:1','/tmp/exp/sweep_v0a1'),
    ('A) tau_arc=-0.8 (단일백본)','/tmp/exp/sweep_asym'),
    ('B) tau_arc=-0.5 (단일백본)','/tmp/exp/sweep_asym05'),
    ('C) 백본앙상블+지터 -0.5','/tmp/exp/sweep_ens2'),
]

def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), np.float32) / 255.

def evaluate(d):
    mses, psnrs, ssims, lps, l2s, linfs, svs, sas, secs = [], [], [], [], [], [], [], [], []
    nfail = [0]
    for p in sorted(glob.glob(d + '/*.png')):
        sid = os.path.basename(p)[:-4]
        cp = f'{CLEAN}/{sid}.png'
        if not os.path.exists(cp):
            continue
        x, xa = arr(cp), arr(p)
        if x.shape != xa.shape:
            continue
        mse = float(((x - xa) ** 2).mean())
        mses.append(mse)
        psnrs.append(10 * np.log10(1 / max(mse, 1e-12)))
        ssims.append(float(ssim(x, xa, channel_axis=2, data_range=1.)))
        lps.append(lpips_d(x, xa))
        j = f'{d}/{sid}.json'
        if os.path.exists(j):
            r = json.load(open(j))
            if not r.get('success', True):      # 실패(δ=0)는 평균에서 제외 — MSE0/PSNR∞ 오염 방지
                mses.pop(); psnrs.pop(); ssims.pop(); lps.pop(); nfail[0] += 1
                continue
            l2s.append(r.get('L2', 0)); linfs.append(r.get('Linf', 0))
            if r.get('s_vae') is not None: svs.append(r['s_vae'])
            if r.get('s_arc') is not None: sas.append(r['s_arc'])
            secs.append(r.get('secs', 0))
    if not mses:
        return None
    m = lambda a: float(np.mean(a)) if a else float('nan')
    return dict(n=len(mses), fail=nfail[0], MSE=m(mses), LPIPS=m(lps), PSNR=m(psnrs), SSIM=m(ssims),
                L2=m(l2s), Linf=m(linfs), s_vae=m(svs), s_arc=m(sas), secs=m(secs))

if __name__ == '__main__':
    rows = {}
    print(f"{'lambda_v : lambda_a':26} {'n':>3} {'실패':>4} {'MSE':>9} {'LPIPS':>7} {'SSIM':>7} {'PSNR':>7} {'L2':>7} {'Linf':>6} {'s_vae':>7} {'s_arc':>7}")
    print('-' * 100)
    for name, d in SETTINGS:
        r = evaluate(d)
        if r is None:
            print(f'{name:22} {"-":>3}  (아직 결과 없음)')
            continue
        rows[name] = r
        print(f"{name:26} {r['n']:3d} {r['fail']:4d} {r['MSE']:9.6f} {r['LPIPS']:7.4f} {r['SSIM']:7.4f} {r['PSNR']:7.2f} "
              f"{r['L2']:7.1f} {r['Linf']:6.0f} {r['s_vae']:7.3f} {r['s_arc']:7.3f}")
    out = os.path.join(os.path.dirname(__file__), '..', 'weight_sweep_imperceptibility.json')
    json.dump(rows, open(out, 'w'), indent=1)
    print('\nsaved ->', os.path.normpath(out))
