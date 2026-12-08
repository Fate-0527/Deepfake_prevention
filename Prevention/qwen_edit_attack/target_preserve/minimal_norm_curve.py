# -*- coding: utf-8 -*-
"""Minimal-norm curve: perturbation size (L2 / median |delta|) vs protection (ISM_src),
for TRUE CW (tau sweep) and PGD (eps sweep). Lower-left = better."""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
PROTD=os.path.join(HERE,"protected")
ism={r[0]:float(r[1]) for r in list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:] if r[1] not in('-','')}
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
x=np.asarray(src.resize((vw,vh)),dtype=np.float64)/255.
kps=np.load(ROOT+"data/source_kps_vae.npy")
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=int(max(0,x0-0.9*fw)); bx1=int(min(vw,x1+0.9*fw)); by0=int(max(0,y0-1.3*fh)); by1=int(min(vh,y1+1.1*fh))

def stats(pf,sf):
    xp=np.asarray(Image.open(os.path.join(PROTD,pf)).convert("RGB"),dtype=np.float64)/255.
    d=xp-x; ad=np.abs(d)*255.; adf=ad[by0:by1,bx0:bx1].ravel()
    return dict(L2=np.sqrt((d**2).sum()), p50=np.percentile(adf,50), p90=np.percentile(adf,90),
                linf=ad.max(), rms=np.sqrt(((d*255)**2).mean()), ism=ism.get(sf,np.nan))

CW=[("τ=−0.1","protect_cw_tau-0.10.png","swap_protect_cw_tau-0.10.png"),
    ("τ=−0.2","protect_cw_tau-0.20.png","swap_protect_cw_tau-0.20.png"),
    ("τ=−0.3","protect_cw_tau-0.30.png","swap_protect_cw_tau-0.30.png"),
    ("τ=−0.4","protect_cw_tau-0.40.png","swap_protect_cw_tau-0.40.png")]
PGD=[("ε16 (EOT없음)","protect_eps016.png","swap_protect_eps016.png"),
     ("ε32 (EOTJ)","protect_eotj_eps032.png","swap_protect_eotj_eps032.png"),
     ("ε64 (EOTJ)","protect_eotj_eps064.png","swap_protect_eotj_eps064.png")]
cw=[(l,stats(p,s)) for l,p,s in CW]; pgd=[(l,stats(p,s)) for l,p,s in PGD]

print(f"{'method':16s}{'L2':>8}{'p50':>7}{'p90':>7}{'Linf':>7}{'RMS':>7}{'ISM':>8}")
print("-"*60)
for tag,rows in (("CW",cw),("PGD",pgd)):
    for l,s in rows:
        print(f"{tag+' '+l:16s}{s['L2']:8.1f}{s['p50']:7.1f}{s['p90']:7.1f}{s['linf']:7.0f}{s['rms']:7.2f}{s['ism']:8.4f}")

PUR="#6a4c93"; ORANGE="#d98324"; NAVY="#1f3b57"
fig,axs=plt.subplots(1,2,figsize=(14,5.6)); fig.patch.set_facecolor("white")
for ax,(xkey,xlab) in zip(axs,[("L2","노이즈 크기  ‖δ‖₂  (작을수록 좋음)"),
                               ("p50","전형적 노이즈  median |δ| (/255, 얼굴박스)  — 지각과 직결")]):
    for rows,col,name,mk in ((cw,PUR,"진짜 CW-L2 (τ 스윕)","o"),(pgd,ORANGE,"PGD-L∞ (ε 스윕)","s")):
        X=[s[xkey] for _,s in rows]; Y=[s["ism"] for _,s in rows]
        o=np.argsort(X); X=[X[i] for i in o]; Y=[Y[i] for i in o]; L=[rows[i][0] for i in o]
        ax.plot(X,Y,"-"+mk,color=col,lw=2.2,ms=9,label=name)
        for xx,yy,ll in zip(X,Y,L): ax.annotate(ll,(xx,yy),textcoords="offset points",xytext=(7,6),fontsize=9,color=col,fontproperties=F)
    ax.axhline(0.30,ls=":",color="#999"); ax.text(ax.get_xlim()[0],0.305,"동일인 임계 0.30",fontsize=9,color="#777",fontproperties=F)
    ax.axhline(0.5703,ls="--",color="#444",lw=1.2); ax.text(ax.get_xlim()[0],0.578,"무보호 0.57",fontsize=9,color="#444",fontproperties=F)
    ax.set_xlabel(xlab,fontproperties=F,fontsize=12); ax.set_ylabel("ISM_src (낮을수록 보호)",fontproperties=F,fontsize=12)
    ax.grid(alpha=.25); ax.legend(prop=FB,fontsize=10); ax.set_ylim(0.10,0.62)
axs[0].set_title("최소노름 곡선: L2 기준",fontproperties=FB,fontsize=13)
axs[1].set_title("지각 기준: 전형적 노이즈 크기",fontproperties=FB,fontsize=13)
fig.suptitle("진짜 CW vs PGD — 왼쪽아래로 갈수록 우수 (적은 노이즈 + 강한 보호)",fontproperties=FB,fontsize=16,color=NAVY,y=1.0)
fig.tight_layout(); out=os.path.join(HERE,"minimal_norm_curve.png"); fig.savefig(out,dpi=125,bbox_inches="tight"); print("\nsaved",out)
