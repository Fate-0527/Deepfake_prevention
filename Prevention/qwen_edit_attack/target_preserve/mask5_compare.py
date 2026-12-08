# -*- coding: utf-8 -*-
"""Compare all 5 face masks side by side on the source image + latent cell counts."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from PIL import Image
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
vw,vh=896,1184; Lh,Lw=vh//8,vw//8
img=np.asarray(Image.open(ROOT+"data/source.webp").convert("RGB").resize((vw,vh)))
kps=np.load(ROOT+"data/source_kps_vae.npy")

# bbox mask
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=max(0,x0-0.9*fw); bx1=min(vw,x1+0.9*fw); by0=max(0,y0-1.3*fh); by1=min(vh,y1+1.1*fh)
lm_bbox=np.zeros((Lh,Lw),bool); lm_bbox[int(by0/8):int(by1/8)+1,int(bx0/8):int(bx1/8)+1]=True

masks=[("① bbox 배율\n(임의 0.9/1.3/1.1)",lm_bbox,"#d98324"),
       ("② ArcFace 역워프\n(정렬 타원)",np.load(ROOT+"data/face_mask_arcface_lm.npy"),"#1f7a8c"),
       ("③ SegFormer 파싱\n(transformer SOTA)",np.load(ROOT+"data/face_mask_segformer_lm.npy"),"#6a4c93"),
       ("④ BiSeNet 파싱\n(CNN 표준)",np.load(ROOT+"data/face_mask_bisenet_lm.npy"),"#2e8b57")]
n=len(masks)
fig,ax=plt.subplots(1,n,figsize=(3.4*n,6.4)); fig.patch.set_facecolor("white")
for a,(t,lm,c) in zip(ax,masks):
    a.imshow(img)
    ov=np.zeros((Lh,Lw,4)); ov[lm]=[*plt.matplotlib.colors.to_rgb(c),0.55]
    a.imshow(np.array(Image.fromarray((ov*255).astype(np.uint8)).resize((vw,vh),Image.NEAREST)),extent=[0,vw,vh,0])
    a.plot(kps[:,0],kps[:,1],"o",ms=6,mfc="white",mec=c,mew=1.6)
    a.set_xlim(300,760); a.set_ylim(470,110); a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{t}\n{int(lm.sum())} latent칸",fontproperties=FB,fontsize=12,color=c,pad=8)
    for sp in a.spines.values(): sp.set_color(c); sp.set_linewidth(3)
fig.suptitle("얼굴 마스크 4종 비교 — 임의 배율 → 정렬 타원 → 파싱 SOTA 2종",fontproperties=FB,fontsize=16,y=1.0)
fig.tight_layout(); fig.savefig(ROOT+"target_preserve/mask5_compare.png",dpi=120,bbox_inches="tight")
print("saved mask5_compare.png")
for t,lm,c in masks: print(f"  {t.splitlines()[0]:22s} {int(lm.sum())}칸")
