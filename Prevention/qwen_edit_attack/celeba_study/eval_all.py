# -*- coding: utf-8 -*-
"""Score everything produced so far into results/metrics.csv.
Visibility (LPIPS/SSIM/pixel stats) needs only original+protected.
Protection (ISM) is added when the swap exists. Safe to re-run at any time.
Run (protect_image env): CUDA_VISIBLE_DEVICES=1 python celeba_study/eval_all.py
"""
import os, glob, csv, json, numpy as np, torch, lpips
from PIL import Image
from skimage.metrics import structural_similarity as ssim

HERE=os.path.dirname(os.path.abspath(__file__))
DEV="cuda" if torch.cuda.is_available() else "cpu"
METHOD=os.environ.get("METHOD","plain")
lp=lpips.LPIPS(net='alex').to(DEV)

rows=[]
for p in sorted(glob.glob(os.path.join(HERE,"protected",f"*_{METHOD}.png"))):
    sid=os.path.basename(p).split("_")[0]
    op=os.path.join(HERE,"sources_ffhq",f"{sid}.png")
    if not os.path.exists(op): continue
    a=np.asarray(Image.open(op).convert("RGB"),dtype=np.float64)/255.
    b=np.asarray(Image.open(p).convert("RGB"),dtype=np.float64)/255.
    if a.shape!=b.shape: continue
    d=b-a; ad=np.abs(d)*255.
    # face-region pixel stats via the arcface latent mask
    reg=ad.reshape(-1,3)
    mz=os.path.join(HERE,"masks_ffhq",f"{sid}.npz")
    if os.path.exists(mz):
        m=np.load(mz)["arcface"]; H,W,_=a.shape
        px=np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((W,H),Image.NEAREST))>127
        if px.any(): reg=ad[px]
    ta=torch.from_numpy(a).permute(2,0,1)[None].float().to(DEV)*2-1
    tb=torch.from_numpy(b).permute(2,0,1)[None].float().to(DEV)*2-1
    with torch.no_grad(): L=float(lp(ta,tb))
    r=dict(id=sid, method=METHOD,
           LPIPS=round(L,5), SSIM=round(float(ssim(a,b,channel_axis=2,data_range=1.0)),5),
           median=round(float(np.median(reg)),2), p90=round(float(np.percentile(reg,90)),2),
           Linf=round(float(ad.max()),1), RMS=round(float(np.sqrt(((d*255)**2).mean())),3),
           L2=round(float(np.sqrt((d**2).sum())),2))
    j=os.path.join(HERE,"protected",f"{sid}_{METHOD}.json")
    if os.path.exists(j):
        m=json.load(open(j)); r["c"]=m.get("c"); r["s_latent"]=round(m.get("s",float('nan')),4)
    r["swap"]=os.path.exists(os.path.join(HERE,"swaps",f"{sid}_{METHOD}.png"))
    rows.append(r)

out=os.path.join(HERE,"results",f"metrics_{METHOD}.csv")
os.makedirs(os.path.dirname(out),exist_ok=True)
if rows:
    keys=list(rows[0].keys())
    with open(out,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    A=lambda k:[r[k] for r in rows if isinstance(r.get(k),(int,float))]
    print(f"{len(rows)} rows -> {out}")
    print(f"  LPIPS  mean {np.mean(A('LPIPS')):.4f}  median {np.median(A('LPIPS')):.4f}")
    print(f"  SSIM   mean {np.mean(A('SSIM')):.4f}")
    print(f"  median|d| mean {np.mean(A('median')):.1f}   L2 mean {np.mean(A('L2')):.1f}")
    print(f"  swaps done: {sum(r['swap'] for r in rows)}/{len(rows)}")
else:
    print("no protected images yet")
