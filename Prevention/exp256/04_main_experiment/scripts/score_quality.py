# -*- coding: utf-8 -*-
"""보호본 화질 비교 (원본 소스 ↔ 보호본).  논문 표 1 의 PSNR·SSIM·LPIPS 부분.
사용: score_quality.py <ids_file> [--fid] [--tag 이름]

지표
  PSNR   10·log10(1/MSE),  MSE 는 조건 전체 평균 (score_all.py 와 같은 정의)
  SSIM   scikit-image, channel_axis=2, data_range=1
  LPIPS  AlexNet
  L∞     최대 화소 편차 (/255) — 평균과 중앙값, 최대
  |d|    평균 절대 편차 (/255)
  ‖δ‖₂   [0,1] 스케일 L2 노름 — 공격 로그의 L2 와 같은 정의
  FID    --fid 일 때만. 표본이 작으면 2048차원 공분산이 저랭크라 의미가 없다
"""
import os, sys, csv, math, warnings
os.environ["CUDA_VISIBLE_DEVICES"] = ""
warnings.filterwarnings("ignore")
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

E = "/data2/deepfake/exp256"
IDS = sys.argv[1]
USE_FID = "--fid" in sys.argv
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "quality"
ids = [l.strip() for l in open(IDS) if l.strip()]

C20 = f"{E}/runs/confirm20/out/main"
CONDS = [
    ("Ours τ0.85/0.75", f"{C20}/C_V085_I075"),
    ("Ours τ0.75/0.70", f"{C20}/C_V075_I070"),
    ("Ours τ0.70/0.65", f"{C20}/C_V070_I065"),
    ("Ours τ0.65/0.65", f"{C20}/C_V065_I065"),
    ("[구] Ours eps8",  f"{E}/prot/celeba/o800e8"),
    ("FaceShield e8",   f"{E}/prot/celeba/fs8"),
    ("FaceShield e12",  f"{E}/prot/celeba/fs12"),
    ("Initiative",      f"{E}/prot/celeba/init"),
    ("Anti-Forgery",    f"{E}/prot/celeba/anti"),
    ("DF-RAP",          f"{E}/prot/celeba/dfrap"),
]
# --extra=이름=폴더 로 조건을 덧붙인다 (새 실험 칸을 기존 표에 끼워 넣을 때)
for _a in sys.argv[2:]:
    if _a.startswith("--extra="):
        _n, _, _d = _a[len("--extra="):].partition("=")
        CONDS.append((_n, _d))
# --only 가 있으면 --extra 로 넣은 조건만 낸다 (기존 조건 재계산 생략)
if "--only" in sys.argv:
    CONDS = [c for c in CONDS if any(c[0] == a[len("--extra="):].partition("=")[0]
                                     for a in sys.argv[2:] if a.startswith("--extra="))]
load = lambda p: np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.

_lp = None
def lpips_fn(a, b):
    global _lp
    import torch
    if _lp is None:
        import lpips; torch.set_num_threads(8)
        _lp = lpips.LPIPS(net="alex", verbose=False).eval()
    with torch.no_grad():
        t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1
        return float(_lp(t(a), t(b)).item())

_inc = None
def inception_feat(a):
    global _inc
    import torch
    if _inc is None:
        from pytorch_fid.inception import InceptionV3
        _inc = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval()
    with torch.no_grad():
        return _inc(torch.from_numpy(a).permute(2, 0, 1)[None])[0].squeeze(-1).squeeze(-1)[0].numpy()

def frechet(m1, s1, m2, s2, eps=1e-6):
    from scipy import linalg
    d = m1 - m2; cm, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(cm).all():
        off = np.eye(s1.shape[0]) * eps; cm = linalg.sqrtm((s1 + off).dot(s2 + off))
    return float(d.dot(d) + np.trace(s1) + np.trace(s2) - 2 * np.trace(np.real(cm)))

src = {i: load(f"{E}/src256/celeba/{i}.png") for i in ids}
sf = None
if USE_FID:
    f = np.stack([inception_feat(src[i]) for i in ids], 0); sf = (f.mean(0), np.cov(f, rowvar=False))

hdr = f"{'조건':17s} {'n':>3s} {'PSNR↑':>7s} {'SSIM↑':>7s} {'LPIPS↓':>7s} {'L∞평균':>7s} {'L∞중앙':>7s} {'L∞최대':>7s} {'|d|':>6s} {'‖δ‖₂':>6s}"
if USE_FID: hdr += f" {'FID↓':>7s}"
print(f"보호본 화질 — 원본 소스 ↔ 보호본, 이미지 {len(ids)}장\n")
print(hdr)
rows = []
for name, d in CONDS:
    MSE, S, LP, LI, MD, L2, F = [], [], [], [], [], [], []
    for i in ids:
        p = f"{d}/{i}.png"
        if not os.path.exists(p): continue
        a, b = src[i], load(p); dd = b - a
        MSE.append(float((dd ** 2).mean())); S.append(float(ssim_fn(a, b, channel_axis=2, data_range=1.0)))
        LP.append(lpips_fn(a, b)); LI.append(float(np.abs(dd).max() * 255)); MD.append(float(np.abs(dd).mean() * 255))
        L2.append(float(np.sqrt((dd ** 2).sum())))
        if USE_FID: F.append(inception_feat(b))
    if not MSE:
        print(f"{name:17s} 자산 없음"); continue
    psnr = 10 * math.log10(1 / max(np.mean(MSE), 1e-12))
    line = (f"{name:17s} {len(MSE):3d} {psnr:7.2f} {np.mean(S):7.4f} {np.mean(LP):7.4f} "
            f"{np.mean(LI):7.1f} {np.median(LI):7.0f} {max(LI):7.0f} {np.mean(MD):6.2f} {np.mean(L2):6.3f}")
    row = [name, len(MSE), f"{psnr:.2f}", f"{np.mean(S):.4f}", f"{np.mean(LP):.4f}",
           f"{np.mean(LI):.2f}", f"{np.median(LI):.0f}", f"{max(LI):.0f}", f"{np.mean(MD):.3f}", f"{np.mean(L2):.4f}"]
    if USE_FID:
        ff = np.stack(F, 0); fid = frechet(sf[0], sf[1], ff.mean(0), np.cov(ff, rowvar=False))
        line += f" {fid:7.2f}"; row.append(f"{fid:.2f}")
    print(line); rows.append(row)
h = ["cond", "n", "PSNR", "SSIM", "LPIPS", "Linf_mean", "Linf_median", "Linf_max", "mean_abs_delta", "L2"]
if USE_FID: h.append("FID")
dst = f"{E}/results/{TAG}.csv"
with open(dst, "w", newline="") as f:
    w = csv.writer(f); w.writerow(h); w.writerows(rows)
print(f"\n-> {dst}")
if USE_FID and len(ids) < 50:
    print(f"[주의] FID 는 표본 {len(ids)}장이라 2048차원 공분산이 저랭크다. 조건 간 상대 비교로도 신뢰하기 어렵다.")
