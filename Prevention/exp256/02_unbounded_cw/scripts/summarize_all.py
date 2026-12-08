# -*- coding: utf-8 -*-
"""전 조건 통합 요약. 결과를 results/SUMMARY.md 에 쓴다."""
import os, glob, math, json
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
CID = {}
for m in ("klein9b", "qwen2511"):
    p = f"{E}/results/tau_cidr_{m}.json"
    if os.path.exists(p): CID[m] = {r["tag"]: r for r in json.load(open(p))["rows"]}
GROUPS = [
 ("bounded (ε=8)", [("G3","c=200, 800스텝 (현 본실험 설정)"),("C50_800","c=50, 800스텝"),
                    ("C25_800","c=25, 800스텝"),("BS","이진탐색 200×4")]),
 ("무제약 CW — τ_vae 스윕", [("UB_tau10","τ 0.10 / -0.50 (과거)"),("UB_same","τ 0.71 / -0.12"),
                    ("UB_t80","τ 0.80 / -0.12"),("UB_t88","τ 0.88 / -0.12"),
                    ("UB_t95","τ 0.95 / -0.12"),("UB_t98","τ 0.98 / -0.12"),
                    ("UB_t99","τ 0.995 / -0.12")]),
 ("무제약 CW — τ_id 축", [("UB_i05","τ 0.88 / -0.05")]),
 ("항 절제 (핵심 검증)", [("UB_noVAE","VAE 항 끔 (ArcFace 만)"),("UB_noID","ArcFace 항 끔 (VAE 만)")]),
]
out = ["# 전 조건 요약  (파일럿 20장)\n",
       "clean ISM: klein9b 0.5285 · qwen2511 0.6263\n",
       "비교군(본실험 n=200): FaceShield e8 LPIPS .0249 / CIDR k9 .2011 q25 .2470\n"]
for title, items in GROUPS:
    out.append(f"\n## {title}\n")
    out.append("| 조건 | L∞ | 평균\\|δ\\| | PSNR↑ | SSIM↑ | LPIPS↓ | s_vae | s_id | CIDR k9 | CIDR q25 | 평균 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for tag, nm in items:
        fs = sorted(glob.glob(f"{E}/tau/{tag}/*.png"))
        if len(fs) < 20:
            out.append(f"| {nm} | — | — | — | — | — | — | — | — | — | (n={len(fs)}) |"); continue
        LI, M, MSE, S, LP = [], [], [], [], []
        for f in fs:
            sid = os.path.basename(f)[:-4]; a, b = L(f"{SRC}/{sid}.png"), L(f)
            d = np.abs(a-b)*255; LI.append(d.max()); M.append(d.mean())
            MSE.append(float(((a-b)**2).mean()))
            S.append(float(ssim_fn(a,b,channel_axis=2,data_range=1.0))); LP.append(lp(a,b))
        js = sorted(glob.glob(f"{E}/tau/{tag}/*.json"))
        sv = np.mean([json.load(open(j))["s_vae"] for j in js])
        si = np.mean([json.load(open(j))["s_id"] for j in js])
        ps = 10*math.log10(1/max(np.mean(MSE),1e-12))
        ck = CID.get("klein9b",{}).get(tag); cq = CID.get("qwen2511",{}).get(tag)
        f1 = f"{ck['cidr']:.4f}" if ck else "—"; f2 = f"{cq['cidr']:.4f}" if cq else "—"
        av = f"**{(ck['cidr']+cq['cidr'])/2:.4f}**" if (ck and cq) else "—"
        out.append(f"| {nm} | {np.mean(LI):.1f} | {np.mean(M):.2f} | {ps:.2f} | {np.mean(S):.4f} | "
                   f"**{np.mean(LP):.4f}** | {sv:.3f} | {si:.3f} | {f1} | {f2} | {av} |")
txt = "\n".join(out)
open(f"{E}/results/SUMMARY.md","w").write(txt)
print(txt)
