# -*- coding: utf-8 -*-
"""Steps 4-5 visual: draw face ellipse in the 112 template, inverse-warp (M^-1) back to original,
then rasterize onto the 8px latent grid -> lm mask."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.font_manager import FontProperties
from skimage import transform as trans
from PIL import Image

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
TEAL="#1f7a8c"; PUR="#6a4c93"; GRN="#2e8b57"; RED="#c1483a"; INK="#22303f"; MUTE="#8b95a1"
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
src=Image.open(ROOT+"data/source.webp").convert("RGB"); vw,vh=896,1184; Lh,Lw=vh//8,vw//8
img=np.asarray(src.resize((vw,vh)))
kps=np.load(ROOT+"data/source_kps_vae.npy").astype(float)
dst=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]])
tf=trans.SimilarityTransform(); tf.estimate(kps,dst); M=tf.params; Minv=np.linalg.inv(M)

# ellipse in template
ex,ey,ra,rb=56,60,52,60
tt=np.linspace(0,2*np.pi,200)
tpl=np.stack([ex+ra*np.cos(tt),ey+rb*np.sin(tt)],1)
orig=(Minv@np.c_[tpl,np.ones(len(tpl))].T).T[:,:2]   # ellipse back in original coords
# latent mask
gx,gy=np.meshgrid(np.arange(Lw)*8+4,np.arange(Lh)*8+4)
lm=Path(orig).contains_points(np.c_[gx.ravel(),gy.ravel()]).reshape(Lh,Lw)

fig,axes=plt.subplots(1,3,figsize=(17,6.6)); fig.patch.set_facecolor("white")

# panel 4: template (112) with ellipse
ax=axes[0]; ax.set_xlim(0,112); ax.set_ylim(112,0); ax.set_aspect("equal")
ax.add_patch(Rectangle((0,0),112,112,fill=False,ec=INK,lw=1.5))
ax.add_patch(Ellipse((ex,ey),2*ra,2*rb,fill=True,fc=PUR,alpha=0.18,ec=PUR,lw=2.5))
ax.scatter(dst[:,0],dst[:,1],s=120,c=TEAL,marker="s",zorder=5,edgecolors="white")
for n,p in zip(["눈","눈","코","입","입"],dst): ax.annotate(n,p,textcoords="offset points",xytext=(6,4),fontproperties=FB,fontsize=9,color=TEAL)
ax.axhline(51.7,ls=":",color=MUTE); ax.text(2,49,"눈 y=51.7 (위 46%)",fontproperties=F,fontsize=9,color=MUTE)
ax.text(56,4,"이마 (눈 위 46% 자동 포함)",ha="center",fontproperties=F,fontsize=9,color=PUR)
ax.set_title("④ 규격(112×112)에 얼굴 타원\n중심(56,60) 반지름(52,60)",fontproperties=FB,fontsize=13,color=PUR,pad=10)

# panel 5: original image + inverse-warped ellipse
ax=axes[1]; ax.imshow(img)
ax.add_patch(Polygon(orig,fill=True,fc=PUR,alpha=0.22,ec=PUR,lw=2.5))
ax.scatter(kps[:,0],kps[:,1],s=80,c=TEAL,marker="o",zorder=5,edgecolors="white")
# show tilt: connect template top/bottom mapped points
top=(Minv@np.array([56,0,1]))[:2]; bot=(Minv@np.array([56,120,1]))[:2]
L=(Minv@np.array([4,60,1]))[:2]; Rr=(Minv@np.array([108,60,1]))[:2]
ax.plot([L[0],Rr[0]],[L[1],Rr[1]],color=RED,lw=2,ls="--")
ax.annotate(f"좌 y={L[1]:.0f}",L,textcoords="offset points",xytext=(-60,0),fontproperties=FB,fontsize=9,color=RED)
ax.annotate(f"우 y={Rr[1]:.0f}",Rr,textcoords="offset points",xytext=(10,0),fontproperties=FB,fontsize=9,color=RED)
ax.set_xlim(300,750); ax.set_ylim(480,120)
ax.set_title("⑤ M inv 역워프 → 원본으로 되돌림\n타원이 얼굴 기울기(3.2°)만큼 비스듬 (좌우 y차 11px)",fontproperties=FB,fontsize=13,color=GRN,pad=10)
ax.set_xticks([]); ax.set_yticks([])

# panel 6: latent grid mask
ax=axes[2]
small=np.asarray(Image.fromarray(img).resize((Lw,Lh),Image.BILINEAR))
ax.imshow(small,extent=[0,Lw,Lh,0])
ov=np.zeros((Lh,Lw,4)); ov[lm]=[*plt.matplotlib.colors.to_rgb(PUR),0.55]
ax.imshow(ov,extent=[0,Lw,Lh,0])
ax.plot(orig[:,0]/8,orig[:,1]/8,color=PUR,lw=2)
for g in range(0,Lw+1,8): ax.axvline(g,color="white",lw=0.3,alpha=0.4)
for g in range(0,Lh+1,8): ax.axhline(g,color="white",lw=0.3,alpha=0.4)
ax.set_xlim(30,90); ax.set_ylim(70,10)
ax.set_title(f"⑤ latent 격자(148×112)에 투영\n타원 내부 = lm 마스크 ({int(lm.sum())}칸)",fontproperties=FB,fontsize=13,color=PUR,pad=10)
ax.set_xticks([]); ax.set_yticks([])

fig.suptitle("④⑤ 템플릿 타원 → 역워프 → latent 마스크  (임의 배율 없이 얼굴 영역 확정)",fontproperties=FB,fontsize=16,color=INK,y=1.0)
fig.tight_layout()
out=ROOT+"target_preserve/step45_explain.png"; fig.savefig(out,dpi=125,bbox_inches="tight",facecolor="white"); print("saved",out,"lm칸:",int(lm.sum()))
