# -*- coding: utf-8 -*-
"""Final mask-strategy verdict: noise (L2 / median|d|) vs protection (ISM) for 4 masks, at matched tau=-0.3."""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
PROTD=os.path.join(HERE,"protected")
ism={r[0]:float(r[1]) for r in list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:] if r[1] not in('-','')}
src=Image.open(ROOT+"data/source.webp").convert("RGB"); vw,vh=896,1184
x=np.asarray(src.resize((vw,vh)),dtype=np.float64)/255.
kps=np.load(ROOT+"data/source_kps_vae.npy")
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=int(max(0,x0-0.9*fw)); bx1=int(min(vw,x1+0.9*fw)); by0=int(max(0,y0-1.3*fh)); by1=int(min(vh,y1+1.1*fh))
def norms(pf):
    xp=np.asarray(Image.open(os.path.join(PROTD,pf)).convert("RGB"),dtype=np.float64)/255.
    d=xp-x; ad=np.abs(d)*255.
    return np.sqrt((d**2).sum()), np.percentile(ad[by0:by1,bx0:bx1],50)
ROWS=[("bbox 배율",918,"protect_cw_tau-0.30.png","swap_protect_cw_tau-0.30.png","#d98324"),
      ("ArcFace 타원",543,"protect_cw_tau-0.30_arcface.png","swap_protect_cw_tau-0.30_arcface.png","#1f7a8c"),
      ("BiSeNet 파싱",423,"protect_cw_tau-0.30_bisenet.png","swap_protect_cw_tau-0.30_bisenet.png","#2e8b57"),
      ("SegFormer 파싱",425,"protect_cw_tau-0.30_segformer.png","swap_protect_cw_tau-0.30_segformer.png","#6a4c93")]
data=[]
print(f"{'mask':16s}{'cells':>7}{'L2':>8}{'p50':>6}{'ISM':>8}")
for lab,c,pf,sf,col in ROWS:
    if not os.path.exists(os.path.join(PROTD,pf)): continue
    L2,p50=norms(pf); v=ism.get(sf,np.nan)
    data.append((lab,c,L2,p50,v,col)); print(f"{lab:16s}{c:>7}{L2:>8.1f}{p50:>6.0f}{v:>8.3f}")

fig,axs=plt.subplots(1,2,figsize=(13.5,5.4)); fig.patch.set_facecolor("white")
# left: noise vs protection scatter
ax=axs[0]
for lab,c,L2,p50,v,col in data:
    ax.scatter(L2,v,s=170,c=col,zorder=4,edgecolors="white",linewidths=1.5)
    ax.annotate(f"{lab}\n({c}칸)",(L2,v),textcoords="offset points",xytext=(9,4),fontproperties=FB,fontsize=10,color=col)
xs=[d[2] for d in data]; ys=[d[4] for d in data]; o=np.argsort(xs)
ax.plot([xs[i] for i in o],[ys[i] for i in o],color="#aaa",lw=1.2,ls="--",zorder=2)
ax.axhline(0.30,ls=":",color="#999"); ax.text(ax.get_xlim()[0],0.305,"동일인 임계 0.30",fontproperties=F,fontsize=9,color="#777")
ax.set_xlabel("노이즈 L2 norm (작을수록 좋음)",fontproperties=F,fontsize=12)
ax.set_ylabel("ISM_src (낮을수록 보호 강함)",fontproperties=F,fontsize=12)
ax.set_title("마스크가 좁을수록 → 노이즈↓ 이지만 보호↓",fontproperties=FB,fontsize=13); ax.grid(alpha=.25)
# right: bars of cells & ISM
ax=axs[1]; labs=[d[0] for d in data]; cells=[d[1] for d in data]; isms=[d[4] for d in data]; cols=[d[5] for d in data]
xp=np.arange(len(data))
ax.bar(xp,isms,color=cols,edgecolor="white"); ax.axhline(0.30,ls=":",color="#999")
for i,(c,v) in enumerate(zip(cells,isms)): ax.text(i,v+0.005,f"{v:.3f}\n{c}칸",ha="center",fontproperties=FB,fontsize=9.5)
ax.set_xticks(xp); ax.set_xticklabels(labs,fontproperties=FB,fontsize=10); ax.set_ylim(0,0.32)
ax.set_ylabel("ISM_src",fontproperties=F,fontsize=12); ax.set_title("보호 강도 (낮을수록 좋음)",fontproperties=FB,fontsize=13); ax.grid(axis="y",alpha=.25)
fig.suptitle("얼굴 마스크 4종 최종 비교 (CW τ=−0.3, 동일 목표)  —  무보호 ISM 0.57",fontproperties=FB,fontsize=15,y=1.0)
fig.tight_layout(); fig.savefig(HERE+"/mask_verdict.png",dpi=125,bbox_inches="tight"); print("\nsaved mask_verdict.png")
