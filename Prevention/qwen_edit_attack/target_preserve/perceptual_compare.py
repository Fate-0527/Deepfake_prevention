# -*- coding: utf-8 -*-
"""Settle 'which noise is more visible': |delta| percentile distribution (not just Linf)
+ zoomed native-resolution face crops of each protected image."""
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
ism={r[0]:r[1] for r in list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:]}
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
x=np.asarray(src.resize((vw,vh)),dtype=np.float64)/255.

# face box (same as attack)
kps=np.load(ROOT+"data/source_kps_vae.npy")
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=int(max(0,x0-0.9*fw)); bx1=int(min(vw,x1+0.9*fw)); by0=int(max(0,y0-1.3*fh)); by1=int(min(vh,y1+1.1*fh))

METHODS=[("PGD-L∞ ε16","protect_eps016.png","swap_protect_eps016.png","#d98324"),
         ("PGD-L∞ ε32 (EOTJ)","protect_eotj_eps032.png","swap_protect_eotj_eps032.png","#1f8a5b"),
         ("진짜 CW-L2 τ=−0.1","protect_cw_tau-0.10.png","swap_protect_cw_tau-0.10.png","#6a4c93")]

print(f"{'method':22s}{'p50':>7}{'p90':>7}{'p99':>7}{'p99.9':>8}{'max':>7}{'RMS':>7}{'ISM':>8}   (|δ| in /255, FACE BOX only)")
print("-"*80)
rows=[]
for lab,pf,sf,col in METHODS:
    xp=np.asarray(Image.open(os.path.join(PROTD,pf)).convert("RGB"),dtype=np.float64)/255.
    d=np.abs(xp-x)*255.
    df=d[by0:by1, bx0:bx1].ravel()          # face box only = where the noise actually is
    p=[np.percentile(df,q) for q in (50,90,99,99.9)]
    rows.append((lab,pf,col,df,xp))
    print(f"{lab:22s}{p[0]:7.2f}{p[1]:7.2f}{p[2]:7.2f}{p[3]:8.2f}{df.max():7.1f}{np.sqrt((df**2).mean()):7.2f}{ism.get(sf,'-'):>8}")

fig=plt.figure(figsize=(16,9.4)); fig.patch.set_facecolor("white")
gs=fig.add_gridspec(2,4,height_ratios=[1.25,1],hspace=0.22,wspace=0.12)
# top: zoomed face crops (native res)
ax=fig.add_subplot(gs[0,0]); ax.imshow(x[by0:by1,bx0:bx1]); ax.set_title("원본 (보호 전)",fontproperties=FB,fontsize=13,color="#1f3b57")
ax.set_xticks([]); ax.set_yticks([])
for j,(lab,pf,col,df,xp) in enumerate(rows):
    a=fig.add_subplot(gs[0,j+1]); a.imshow(xp[by0:by1,bx0:bx1]); a.set_xticks([]); a.set_yticks([])
    a.set_title(lab,fontproperties=FB,fontsize=13,color=col)
    for sp in a.spines.values(): sp.set_color(col); sp.set_linewidth(3)
# bottom: |delta| histogram (face box)
axh=fig.add_subplot(gs[1,:])
for lab,pf,col,df,xp in rows:
    axh.hist(df,bins=200,range=(0,40),histtype="step",lw=2.2,color=col,label=lab,density=True)
axh.set_xlabel("|δ| (/255)  — 얼굴 박스 내 픽셀",fontproperties=F,fontsize=12)
axh.set_ylabel("밀도",fontproperties=F,fontsize=12)
axh.set_title("노이즈 크기 분포 — 오른쪽으로 갈수록 잘 보임 (Linf 단일 최대값보다 이게 지각과 맞음)",fontproperties=FB,fontsize=13)
axh.legend(prop=FB); axh.grid(alpha=.25)
fig.suptitle("어느 노이즈가 실제로 더 잘 보이나 : 얼굴 확대 + |δ| 분포",fontproperties=FB,fontsize=17,color="#1f3b57",y=0.98)
out=os.path.join(HERE,"perceptual_compare.png"); fig.savefig(out,dpi=120,bbox_inches="tight"); print("\nsaved",out)
