# -*- coding: utf-8 -*-
"""BiSeNet face-parsing mask (same crop+identity+latent-projection pipeline as SegFormer).
BiSeNet label ids (zllrunning): 1 skin,2 l_brow,3 r_brow,4 l_eye,5 r_eye,6 eyeg,7 l_ear,8 r_ear,
9 earr,10 nose,11 mouth,12 u_lip,13 l_lip,14 neck,15 neck_l,16 cloth,17 hair,18 hat."""
import os, sys, numpy as np, torch
from PIL import Image
import torchvision.transforms as T
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bisenet_model import BiSeNet

ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.dirname(os.path.abspath(__file__)); DEV="cuda:0"
IDENTITY={1,2,3,4,5,10,11,12,13}   # skin,brows,eyes,nose,mouth,lips  (SegFormer와 동일 부위)
vw,vh=896,1184; Lh,Lw=vh//8,vw//8

net=BiSeNet(19).to(DEV)
sd=torch.load(os.path.join(HERE,"bisenet_ckpt","79999_iter.pth"),map_location=DEV)
net.load_state_dict(sd); net.eval()

src=Image.open(ROOT+"data/source.webp").convert("RGB").resize((vw,vh))
kps=np.load(ROOT+"data/source_kps_vae.npy")
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
cx0=int(max(0,x0-1.4*fw)); cx1=int(min(vw,x1+1.4*fw)); cy0=int(max(0,y0-1.8*fh)); cy1=int(min(vh,y1+1.8*fh))
crop=src.crop((cx0,cy0,cx1,cy1))
tf=T.Compose([T.Resize((512,512)),T.ToTensor(),T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
with torch.no_grad():
    out=net(tf(crop).unsqueeze(0).to(DEV))
seg512=out[0].argmax(0).cpu().numpy()
segc=np.array(Image.fromarray(seg512.astype(np.uint8)).resize((cx1-cx0,cy1-cy0),Image.NEAREST))
seg=np.zeros((vh,vw),np.int64); seg[cy0:cy1,cx0:cx1]=segc

idmask=np.isin(seg,list(IDENTITY))
cell=idmask.reshape(Lh,8,Lw,8).mean(axis=(1,3)); lm=cell>=0.5
np.save(ROOT+"data/face_mask_bisenet_lm.npy", lm)
print(f"BiSeNet 신원마스크: 픽셀 {idmask.mean()*100:.1f}%  → latent {int(lm.sum())}/{Lh*Lw}칸 ({lm.mean()*100:.1f}%)")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
fig,ax=plt.subplots(1,3,figsize=(13,5.6)); fig.patch.set_facecolor("white")
ax[0].imshow(src); ax[0].set_title("원본",fontproperties=FB,fontsize=12)
ax[1].imshow(seg,cmap="tab20"); ax[1].set_title("BiSeNet 19-class 파싱",fontproperties=FB,fontsize=12)
ov=np.array(src).copy(); ov[idmask]=(ov[idmask]*0.4+np.array([60,120,180])*0.6).astype(np.uint8)
ax[2].imshow(ov); ax[2].set_title(f"신원 부위 마스크 = {int(lm.sum())} latent칸",fontproperties=FB,fontsize=12)
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(ROOT+"target_preserve/bisenet_parse.png",dpi=120,bbox_inches="tight"); print("saved bisenet_parse.png")
