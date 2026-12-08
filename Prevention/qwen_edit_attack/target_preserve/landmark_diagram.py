# -*- coding: utf-8 -*-
"""How the face region is derived: 5 landmarks -> tight box -> expanded box -> latent grid cells."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from PIL import Image
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
INK="#22303f"; RED="#c1483a"; AMB="#d98324"; TEAL="#1f7a8c"; PUR="#6a4c93"; MUTE="#8b95a1"

src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
img=np.asarray(src.resize((vw,vh)))
kps=np.load(ROOT+"data/source_kps_vae.npy")
names=["왼쪽 눈","오른쪽 눈","코끝","입 왼끝","입 오른끝"]
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=max(0,x0-0.9*fw); bx1=min(vw,x1+0.9*fw); by0=max(0,y0-1.3*fh); by1=min(vh,y1+1.1*fh)
Lh,Lw=vh//8,vw//8
r0,r1=int(by0/8),int(by1/8)+1; c0,c1=int(bx0/8),int(bx1/8)+1
lm=np.zeros((Lh,Lw),bool); lm[r0:r1,c0:c1]=True

# zoom window around the face for panels 1-3
pad=170
zx0,zx1=int(max(0,bx0-pad)),int(min(vw,bx1+pad)); zy0,zy1=int(max(0,by0-pad)),int(min(vh,by1+pad))

fig,axes=plt.subplots(1,4,figsize=(20,7.4)); fig.patch.set_facecolor("white")

# ---- panel 1: landmarks ----
ax=axes[0]; ax.imshow(img); ax.set_xlim(zx0,zx1); ax.set_ylim(zy1,zy0)
# labels pushed OUTSIDE the face, connected by leader lines
lab_pos=[(zx0+24,zy0+58),(zx1-24,zy0+58),(zx1-24,zy0+150),(zx0+24,zy1-70),(zx1-24,zy1-70)]
lab_ha =["left","right","right","left","right"]
for i,(p,n) in enumerate(zip(kps,names)):
    ax.plot(p[0],p[1],"o",ms=13,mfc=RED,mec="white",mew=2.2,zorder=6)
    lx,ly=lab_pos[i]
    ax.annotate(f"{i}. {n}  ({p[0]:.0f}, {p[1]:.0f})",xy=(p[0],p[1]),xytext=(lx,ly),
                ha=lab_ha[i],va="center",fontproperties=FB,fontsize=10.5,color="white",zorder=7,
                bbox=dict(boxstyle="round,pad=0.35",fc=RED,ec="none",alpha=0.95),
                arrowprops=dict(arrowstyle="-",color=RED,lw=1.6,alpha=0.9,
                                connectionstyle="arc3,rad=0.12"))
ax.set_title("① insightface(SCRFD) 로 랜드마크 5점\n(공격 전 1회, .npy 저장)",fontproperties=FB,fontsize=13,color=RED,pad=10)

# ---- panel 2: tight box ----
ax=axes[1]; ax.imshow(img); ax.set_xlim(zx0,zx1); ax.set_ylim(zy1,zy0)
ax.plot(kps[:,0],kps[:,1],"o",ms=9,mfc=RED,mec="white",mew=1.8,zorder=5)
ax.add_patch(Rectangle((x0,y0),fw,fh,fill=False,ec=AMB,lw=3,zorder=4))
ax.annotate("",xy=(x1,y0-26),xytext=(x0,y0-26),arrowprops=dict(arrowstyle="<->",color=AMB,lw=2.2))
ax.text((x0+x1)/2,y0-42,f"fw = {fw:.1f}",ha="center",fontproperties=FB,fontsize=12,color="white",
        bbox=dict(boxstyle="round,pad=0.3",fc=AMB,ec="none",alpha=0.95))
ax.annotate("",xy=(x1+26,y1),xytext=(x1+26,y0),arrowprops=dict(arrowstyle="<->",color=AMB,lw=2.2))
ax.text(x1+40,(y0+y1)/2,f"fh = {fh:.1f}",va="center",ha="left",fontproperties=FB,fontsize=12,color="white",
        bbox=dict(boxstyle="round,pad=0.3",fc=AMB,ec="none",alpha=0.95))
ax.set_title(f"② 5점을 감싸는 최소 사각형\n{fw:.0f} × {fh:.0f} px — 이마·턱이 없음",fontproperties=FB,fontsize=13,color=AMB,pad=10)

# ---- panel 3: expanded box ----
ax=axes[2]; ax.imshow(img); ax.set_xlim(zx0,zx1); ax.set_ylim(zy1,zy0)
ax.add_patch(Rectangle((x0,y0),fw,fh,fill=False,ec=AMB,lw=2,ls="--",zorder=4))
ax.add_patch(Rectangle((bx0,by0),bx1-bx0,by1-by0,fill=False,ec=TEAL,lw=3.4,zorder=5))
ax.plot(kps[:,0],kps[:,1],"o",ms=7,mfc=RED,mec="white",mew=1.5,zorder=6)
for (xa,ya,xb,yb,lab,off) in [(x0,(y0+y1)/2,bx0,(y0+y1)/2,"0.9·fw",(-4,-16)),
                              ((x0+x1)/2,y0,(x0+x1)/2,by0,"1.3·fh",(8,-4)),
                              ((x0+x1)/2,y1,(x0+x1)/2,by1,"1.1·fh",(8,4))]:
    ax.annotate("",xy=(xb,yb),xytext=(xa,ya),arrowprops=dict(arrowstyle="->",color=TEAL,lw=2.2))
    ax.text((xa+xb)/2+off[0],(ya+yb)/2+off[1],lab,fontproperties=FB,fontsize=10.5,color=TEAL,
            bbox=dict(boxstyle="round,pad=0.25",fc="white",ec="none",alpha=0.85))
ax.set_title(f"③ 배율로 확장 → 얼굴 사각형\n{bx1-bx0:.0f} × {by1-by0:.0f} px",fontproperties=FB,fontsize=13,color=TEAL,pad=10)

# ---- panel 4: latent grid ----
ax=axes[3]
small=np.asarray(Image.fromarray(img).resize((Lw,Lh),Image.BILINEAR))
ax.imshow(small,extent=[0,Lw,Lh,0])
ov=np.zeros((Lh,Lw,4)); ov[lm]=[0.42,0.30,0.58,0.62]
ax.imshow(ov,extent=[0,Lw,Lh,0],zorder=3)
ax.add_patch(Rectangle((c0,r0),c1-c0,r1-r0,fill=False,ec=PUR,lw=3,zorder=4))
for g in range(0,Lw+1,8): ax.axvline(g,color="white",lw=0.35,alpha=0.5,zorder=2)
for g in range(0,Lh+1,8): ax.axhline(g,color="white",lw=0.35,alpha=0.5,zorder=2)
ax.set_xlim(0,Lw); ax.set_ylim(Lh,0)
ax.set_title(f"④ ÷8 → latent 격자 {Lh}×{Lw}\n보라 = lm (True {int(lm.sum())}칸, 전체의 {lm.sum()/lm.size*100:.1f}%)",
             fontproperties=FB,fontsize=13,color=PUR,pad=10)
ax.text(Lw*0.5,Lh*0.965,f"행 {r0}~{r1}  ({r1-r0}행)   열 {c0}~{c1}  ({c1-c0}열)   →  {r1-r0}×{c1-c0} = {int(lm.sum())}",
        ha="center",fontproperties=FB,fontsize=10.5,color="white",
        bbox=dict(boxstyle="round,pad=0.4",fc=PUR,ec="none",alpha=0.9))

for a in axes: a.set_xticks([]); a.set_yticks([])
fig.suptitle("얼굴 영역 추출 과정 — 랜드마크 5점에서 latent 격자 918칸까지",fontproperties=FB,fontsize=18,color=INK,y=1.0)
fig.tight_layout()
out=os.path.join(HERE,"landmark_diagram.png"); fig.savefig(out,dpi=120,bbox_inches="tight",facecolor="white")
print("saved",out)
