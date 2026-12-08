# -*- coding: utf-8 -*-
"""bounded c 스윕 + 무제약 CW 통합 표. 화질(LPIPS/PSNR/SSIM) + 방어(CIDR)."""
import os, glob, math, json, sys
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
import torch, lpips
torch.set_num_threads(10)
E = "/data2/deepfake/exp256"; SRC = f"{E}/pilot/src256"
_lp = lpips.LPIPS(net="alex", verbose=False).eval()
def L(p): return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.
def lp(a, b):
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad(): return float(_lp(t(a), t(b)).item())

GROUPS = [
 ("■ bounded (ε=8) — c 스윕, 200스텝", [
   ("V3", "c=200"), ("C50", "c=50"), ("C20", "c=20"), ("C5", "c=5")]),
 ("■ bounded (ε=8) — 800스텝", [
   ("G3", "c=200 (현재 설정)"), ("C50_800", "c=50"), ("C25_800", "c=25")]),
 ("■ bounded (ε=8) — 이진탐색", [("BS", "200×4, c≈25")]),
 ("■ 무제약 CW — τ 스윕 (c 이진탐색)", [
   ("UB_tau10", "τ=0.10 (과거 설정)"), ("UB_same", "τ=0.71"),
   ("UB_t80", "τ=0.80"), ("UB_t88", "τ=0.88")]),
]
CID = {}
for m in ("klein9b", "qwen2511"):
    p = f"{E}/results/tau_cidr_{m}.json"
    if os.path.exists(p):
        CID[m] = {r["tag"]: r for r in json.load(open(p))["rows"]}

hdr = (f"{'조건':22s}{'L∞':>7s}{'평균|d|':>8s}{'PSNR↑':>7s}{'SSIM↑':>8s}{'LPIPS↓':>8s}"
       f"{'s_vae':>7s}{'s_id':>7s}{'CIDR k9↑':>10s}{'CIDR q25↑':>10s}{'보호율 k9':>9s}")
for title, items in GROUPS:
    print(f"\n{title}")
    print(hdr); print("-" * len(hdr))
    for tag, nm in items:
        fs = sorted(glob.glob(f"{E}/tau/{tag}/*.png"))
        if len(fs) < 20:
            print(f"{nm:22s}  (n={len(fs)}, 미완)"); continue
        LI, M, MSE, S, LP = [], [], [], [], []
        for f in fs:
            sid = os.path.basename(f)[:-4]
            a, b = L(f"{SRC}/{sid}.png"), L(f)
            d = np.abs(a - b) * 255
            LI.append(d.max()); M.append(d.mean()); MSE.append(float(((a - b) ** 2).mean()))
            S.append(float(ssim_fn(a, b, channel_axis=2, data_range=1.0))); LP.append(lp(a, b))
        js = sorted(glob.glob(f"{E}/tau/{tag}/*.json"))
        sv = np.mean([json.load(open(j))["s_vae"] for j in js]) if js else float("nan")
        si = np.mean([json.load(open(j))["s_id"] for j in js]) if js else float("nan")
        ps = 10 * math.log10(1 / max(np.mean(MSE), 1e-12))
        g = lambda m, k: (f"{CID[m][tag][k]:.4f}" if m in CID and tag in CID[m] else "—")
        pr = (f"{CID['klein9b'][tag]['prot']*100:.0f}%"
              if "klein9b" in CID and tag in CID["klein9b"] else "—")
        print(f"{nm:22s}{np.mean(LI):7.1f}{np.mean(M):8.2f}{ps:7.2f}{np.mean(S):8.4f}"
              f"{np.mean(LP):8.4f}{sv:7.3f}{si:7.3f}{g('klein9b','cidr'):>10s}{g('qwen2511','cidr'):>10s}{pr:>9s}")
print("\n참고 (본실험 n=200): FaceShield e8 LPIPS 0.0249 / CIDR klein9b 0.2011 · qwen2511 0.2470")
print("                     Initiative LPIPS 0.0267 / CIDR klein9b 0.2497 · qwen2511 0.1601")
