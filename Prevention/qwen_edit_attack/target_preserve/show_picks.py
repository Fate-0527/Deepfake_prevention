# -*- coding: utf-8 -*-
"""Show the 10 selected CelebA-HQ sources + their face-parse mask (skin+brows+eyes+nose+lips)."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
IMGD="/data2/FaceDataset/CelebA_HQ/1024"; ANNO="/data2/FaceDataset/CelebA_HQ/CelebAMask-HQ-mask-anno"
POSE={int(l.split()[0].split('.')[0]):l.split() for l in open("/data2/FaceDataset/CelebA_HQ/CelebAMask-HQ-pose-anno.txt").read().splitlines()[2:] if len(l.split())>=4}
picks=np.load(ROOT+"data/celeba_picks.npy")

# face parts = the "face" region for A3 (exclude hair/cloth/neck/ears/background)
FACE_PARTS=["skin","nose","l_eye","r_eye","l_brow","r_brow","u_lip","l_lip","mouth"]
def parse_face(idx):
    m=np.zeros((512,512),bool)
    for part in FACE_PARTS:
        p=os.path.join(ANNO,str(idx//2000),f"{idx:05d}_{part}.png")
        if os.path.exists(p):
            a=np.asarray(Image.open(p).convert("L")); m|=a>127
    return m

n=len(picks)
fig,axes=plt.subplots(2,n,figsize=(2.0*n,4.4)); fig.patch.set_facecolor("white")
for j,idx in enumerate(picks):
    img=Image.open(os.path.join(IMGD,f"img{int(idx):08d}.jpeg")).convert("RGB")
    m=parse_face(int(idx))
    axes[0,j].imshow(img)
    yaw=float(POSE[int(idx)][1])
    axes[0,j].set_title(f"#{int(idx)}\nyaw={yaw:+.0f}°",fontproperties=FB,fontsize=9)
    # overlay mask (resize to 1024 for display)
    mm=np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((1024,1024),Image.NEAREST))>127
    ov=np.zeros((1024,1024,4)); ov[mm]=[0.12,0.55,0.62,0.55]
    axes[1,j].imshow(img); axes[1,j].imshow(ov)
    for i in (0,1): axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
axes[0,0].set_ylabel("소스",fontproperties=FB,fontsize=11); axes[1,0].set_ylabel("A3 파싱 마스크",fontproperties=FB,fontsize=11)
fig.suptitle("CelebA-HQ 선별 10장 + 얼굴 파싱 마스크 (skin+eyes+brows+nose+lips)",fontproperties=FB,fontsize=13,y=1.02)
fig.tight_layout()
out=ROOT+"target_preserve/celeba_picks.png"; fig.savefig(out,dpi=115,bbox_inches="tight"); print("saved",out)
PY_DONE=1
