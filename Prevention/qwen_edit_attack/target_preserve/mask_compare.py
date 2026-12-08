# -*- coding: utf-8 -*-
"""Compare face-region masks: (A) my arbitrary bbox-expansion vs (B) ArcFace inverse-warp,
and (C) show how subjective the expansion ratio is by sweeping it."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib.font_manager import FontProperties
from skimage import transform as trans
from PIL import Image

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
INK="#22303f"; RED="#c1483a"; TEAL="#1f7a8c"; PUR="#6a4c93"; AMB="#d98324"; MUTE="#8b95a1"

src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=896,1184                       # = calculate_dimensions(VAE_IMAGE_SIZE, src ratio), matches kps frame
img=np.asarray(src.resize((vw,vh))); Lh,Lw=vh//8,vw//8
kps=np.load(ROOT+"data/source_kps_vae.npy").astype(np.float32)

# ---------- (A) my bbox-expansion mask ----------
def mask_bbox(ux,uy_top,uy_bot):
    x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
    bx0=max(0,x0-ux*fw); bx1=min(vw,x1+ux*fw); by0=max(0,y0-uy_top*fh); by1=min(vh,y1+uy_bot*fh)
    lm=np.zeros((Lh,Lw),bool); lm[int(by0/8):int(by1/8)+1,int(bx0/8):int(bx1/8)+1]=True
    return lm,(bx0,by0,bx1,by1)
lmA,boxA=mask_bbox(0.9,1.3,1.1)

# ---------- (B) ArcFace inverse-warp mask ----------
arcface_dst=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                      [41.5493,92.3655],[70.7299,92.2041]],dtype=np.float32)
tform=trans.SimilarityTransform(); tform.estimate(kps,arcface_dst)
M=tform.params  # 3x3, maps original -> 112 template
Minv=np.linalg.inv(M)
# define "face region" in the 112 template: the full aligned crop is the face by construction.
# use a face ellipse inscribed in 112x112 (a bit inset) to avoid corners=background.
tt=np.linspace(0,2*np.pi,120)
ex,ey,ra,rb=56,60,52,60   # ellipse center/radii in template px (covers forehead..chin)
tpl_ellipse=np.stack([ex+ra*np.cos(tt), ey+rb*np.sin(tt)],1).astype(np.float32)
# map template ellipse back to original coords
ones=np.ones((len(tpl_ellipse),1),np.float32)
orig_poly=(Minv @ np.concatenate([tpl_ellipse,ones],1).T).T[:,:2]  # (120,2) in original px
# rasterize polygon onto latent grid
from matplotlib.path import Path
gx,gy=np.meshgrid(np.arange(Lw)*8+4, np.arange(Lh)*8+4)  # latent cell centers in original px
inside=Path(orig_poly).contains_points(np.stack([gx.ravel(),gy.ravel()],1)).reshape(Lh,Lw)
lmB=inside

print(f"(A) bbox 0.9/1.3/1.1 : {int(lmA.sum())} 칸  ({lmA.mean()*100:.1f}%)")
print(f"(B) ArcFace inv-warp : {int(lmB.sum())} 칸  ({lmB.mean()*100:.1f}%)")
print(f"    회전각 M: {np.degrees(np.arctan2(M[1,0],M[0,0])):+.1f}도, 스케일 {np.sqrt(M[0,0]**2+M[0,1]**2):.3f}")

# ---------- figure ----------
fig=plt.figure(figsize=(19,7.6)); fig.patch.set_facecolor("white")
gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.12],wspace=0.1)

def show_mask(ax,lm,title,col,poly=None,box=None):
    ax.imshow(img)
    ov=np.zeros((Lh,Lw,4)); ov[lm]=[*plt.matplotlib.colors.to_rgb(col),0.5]
    ax.imshow(np.array(Image.fromarray((ov*255).astype(np.uint8)).resize((vw,vh),Image.NEAREST)),extent=[0,vw,vh,0])
    ax.plot(kps[:,0],kps[:,1],"o",ms=8,mfc="white",mec=col,mew=2,zorder=6)
    if box is not None:
        bx0,by0,bx1,by1=box; ax.add_patch(Rectangle((bx0,by0),bx1-bx0,by1-by0,fill=False,ec=col,lw=2.5,zorder=5))
    if poly is not None:
        ax.add_patch(Polygon(poly,fill=False,ec=col,lw=2.5,zorder=5))
    ax.set_xlim(0,vw); ax.set_ylim(vh,0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title,fontproperties=FB,fontsize=13,color=col,pad=8)

axA=fig.add_subplot(gs[0,0]); show_mask(axA,lmA,f"(A) bbox 배율 확장\n0.9 / 1.3 / 1.1  ·  {int(lmA.sum())}칸  ·  회전 무시",RED,box=boxA)
axB=fig.add_subplot(gs[0,1]); show_mask(axB,lmB,f"(B) ArcFace 역워프\n템플릿 정합 → M inv  ·  {int(lmB.sum())}칸  ·  회전 보정",TEAL,poly=orig_poly)

fig.suptitle("얼굴 마스크: 내 임의 배율(A)  vs  ArcFace 표준 역워프(B)",fontproperties=FB,fontsize=17,color=INK,y=1.0)
fig.tight_layout()
out=os.path.join(HERE,"mask_compare.png"); fig.savefig(out,dpi=118,bbox_inches="tight",facecolor="white"); print("saved",out)
