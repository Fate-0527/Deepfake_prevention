# -*- coding: utf-8 -*-
"""Mask ablation grid: bbox(hand-picked ratios) vs ArcFace inverse-warp, at the same tau.
Rows: mask overlay | protected image | amplified delta | swap output(face crop)."""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib.font_manager import FontProperties
from PIL import Image

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
PROTD=os.path.join(HERE,"protected"); OUTD=os.path.join(HERE,"outputs")
INK="#22303f"; RED="#c1483a"; TEAL="#1f7a8c"; MUTE="#8b95a1"
ism={r[0]:r[1] for r in list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:]}

VW,VH=896,1184; LH,LW=VH//8,VW//8
src=Image.open(ROOT+"data/source.webp").convert("RGB")
x=np.asarray(src.resize((VW,VH)),dtype=np.float64)/255.
kps=np.load(ROOT+"data/source_kps_vae.npy")
# bbox mask
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=max(0,x0-0.9*fw); bx1=min(VW,x1+0.9*fw); by0=max(0,y0-1.3*fh); by1=min(VH,y1+1.1*fh)
lmA=np.zeros((LH,LW),bool); lmA[int(by0/8):int(by1/8)+1,int(bx0/8):int(bx1/8)+1]=True
lmB=np.load(ROOT+"data/face_mask_arcface.npy")
polyB=np.load(ROOT+"data/face_poly_arcface.npy")

# face crop window
pad=150; zx0,zx1=int(max(0,bx0-pad)),int(min(VW,bx1+pad)); zy0,zy1=int(max(0,by0-pad)),int(min(VH,by1+pad))
AMP=8
COLS=[dict(name="(A) bbox 배율  0.9/1.3/1.1", cells=int(lmA.sum()), lm=lmA, col=RED,
           prot="protect_cw_tau-0.30.png", swap="swap_protect_cw_tau-0.30.png", box=(bx0,by0,bx1,by1), poly=None),
      dict(name="(B) ArcFace 역워프", cells=int(lmB.sum()), lm=lmB, col=TEAL,
           prot="protect_cw_tau-0.30_arcface.png", swap="swap_protect_cw_tau-0.30_arcface.png", box=None, poly=polyB)]

def stats(pf):
    xp=np.asarray(Image.open(os.path.join(PROTD,pf)).convert("RGB"),dtype=np.float64)/255.
    d=xp-x; ad=np.abs(d)*255.
    reg=ad[int(by0):int(by1),int(bx0):int(bx1)].ravel()
    return xp,d,dict(L2=np.sqrt((d**2).sum()),p50=np.percentile(reg,50),
                     linf=ad.max(),rms=np.sqrt(((d*255)**2).mean()))

fig,axes=plt.subplots(4,2,figsize=(10.6,19.4)); fig.patch.set_facecolor("white")
for j,C in enumerate(COLS):
    xp,d,st=stats(C["prot"]); col=C["col"]
    # row0: mask
    ax=axes[0,j]; ax.imshow(x)
    ov=np.zeros((LH,LW,4)); ov[C["lm"]]=[*plt.matplotlib.colors.to_rgb(col),0.5]
    ax.imshow(np.array(Image.fromarray((ov*255).astype(np.uint8)).resize((VW,VH),Image.NEAREST)),extent=[0,VW,VH,0])
    if C["box"]: b=C["box"]; ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,ec=col,lw=2.4))
    if C["poly"] is not None: ax.add_patch(Polygon(C["poly"],fill=False,ec=col,lw=2.4))
    ax.plot(kps[:,0],kps[:,1],"o",ms=6,mfc="white",mec=col,mew=1.6)
    ax.set_xlim(zx0,zx1); ax.set_ylim(zy1,zy0)
    ax.set_title(f"{C['name']}\n손실이 보는 latent {C['cells']}칸",fontproperties=FB,fontsize=13,color=col,pad=8)
    # row1: protected
    axes[1,j].imshow(xp[zy0:zy1,zx0:zx1])
    axes[1,j].set_xlabel(f"L2={st['L2']:.1f}   median|δ|={st['p50']:.0f}   RMS={st['rms']:.2f}",
                         fontproperties=FB,fontsize=11,color=col)
    # row2: delta
    axes[2,j].imshow(np.clip(0.5+d[zy0:zy1,zx0:zx1]*AMP,0,1))
    axes[2,j].set_xlabel(f"δ ×{AMP} 증폭",fontproperties=F,fontsize=11,color=MUTE)
    # row3: swap output
    sp=os.path.join(OUTD,C["swap"])
    if os.path.exists(sp):
        so=np.asarray(Image.open(sp).convert("RGB"))/255.
        h,w,_=so.shape; axes[3,j].imshow(so[:int(h*0.42),int(w*0.22):int(w*0.86)])
        v=ism.get(C["swap"],"-")
        ok = (v!="-" and float(v)<0.30)
        axes[3,j].set_xlabel(f"ISM_src={v}   {'보호됨 (<0.30)' if ok else ''}",
                             fontproperties=FB,fontsize=12,color="#1f8a5b" if ok else RED)
    else:
        axes[3,j].text(.5,.5,"(스왑 대기)",ha="center",va="center",fontproperties=F,fontsize=13,color=MUTE)
        axes[3,j].set_facecolor("#f3f4f6")
    for i in range(4):
        axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
        for s in axes[i,j].spines.values(): s.set_color(col); s.set_linewidth(2.6)
for i,lab in enumerate(["① 마스크 (손실 범위)","② 보호 이미지","③ 노이즈 δ","④ 스왑 출력"]):
    axes[i,0].set_ylabel(lab,fontproperties=FB,fontsize=13,color=INK)
fig.suptitle("마스크 ablation — 같은 CW, 같은 τ=−0.3",fontproperties=FB,fontsize=17,color=INK,y=0.997)
fig.tight_layout()
out=os.path.join(HERE,"mask_ablation_grid.png"); fig.savefig(out,dpi=115,bbox_inches="tight",facecolor="white")
print("saved",out)
for C in COLS:
    _,_,st=stats(C["prot"]); print(f"{C['name']:26s} cells={C['cells']:4d}  L2={st['L2']:6.2f}  p50={st['p50']:5.1f}  RMS={st['rms']:5.2f}  ISM={ism.get(C['swap'],'-')}")
