# -*- coding: utf-8 -*-
"""핵심비교 A 지표: 각 방어(ours/pg/pgd)의 은닉성 + 편집교란을 계산·비교표 출력.
은닉성: x(source) vs x_adv(protected)  — PSNR/SSIM/LPIPS (섭동이 안 보여야)
교란:   edit(clean) vs edit(method)    — LPIPS↑/SSIM↓ (편집이 깨져야) + BRISQUE(edit)
protect_image env. Run: python metrics_sd15.py
"""
import os, glob, numpy as np, torch, lpips, piq, statistics as st
from PIL import Image
from skimage.metrics import structural_similarity as ssim
HERE=os.path.dirname(os.path.abspath(__file__))
lp=lpips.LPIPS(net='alex').to('cpu')
def arr(p): return np.asarray(Image.open(p).convert("RGB").resize((512,512)),np.float32)/255.
def t(a): return torch.from_numpy(a).permute(2,0,1)[None]
def L(a,b):
    with torch.no_grad(): return float(lp(t(a)*2-1,t(b)*2-1))
def S(a,b): return float(ssim(a,b,channel_axis=2,data_range=1.))
def PS(a,b):
    mse=float(((a-b)**2).mean()); return 99 if mse==0 else 10*np.log10(1/mse)
def BR(a):
    with torch.no_grad(): return float(piq.brisque(t(a).clamp(0,1),data_range=1.))

METHODS={"ours":"protected_ours","ours_whole":"protected_ours_whole","pg (PhotoGuard)":"protected_pg","pgd":"protected_pgd"}
srcs=sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"{HERE}/sources/*.png"))
print(f"n sources={len(srcs)}\n")
print(f"{'method':<16}{'PSNR↑':>8}{'SSIM↑':>8}{'LPIPS↓':>8} | {'disrupt_LPIPS↑':>15}{'disrupt_SSIM↓':>14}{'BRISQUE_edit':>13}")
print(f"{'(은닉성)':<16}{'':>24} | {'(편집교란)':>15}")
for name,d in METHODS.items():
    imp_p=[];imp_s=[];imp_l=[]; dis_l=[];dis_s=[];br=[]
    for sid in srcs:
        xa=f"{HERE}/{d}/{sid}.png"; x=f"{HERE}/sources/{sid}.png"
        ec=f"{HERE}/edits/clean/{sid}.png"; em=f"{HERE}/edits/{name.split()[0]}/{sid}.png"
        if not (os.path.exists(xa) and os.path.exists(em)): continue
        A,X=arr(xa),arr(x); imp_p.append(PS(X,A)); imp_s.append(S(X,A)); imp_l.append(L(X,A))
        EC,EM=arr(ec),arr(em); dis_l.append(L(EC,EM)); dis_s.append(S(EC,EM)); br.append(BR(EM))
    m=lambda v: st.mean(v) if v else float('nan')
    print(f"{name:<16}{m(imp_p):>8.2f}{m(imp_s):>8.3f}{m(imp_l):>8.3f} | {m(dis_l):>15.3f}{m(dis_s):>14.3f}{m(br):>13.2f}  (n={len(dis_l)})")
