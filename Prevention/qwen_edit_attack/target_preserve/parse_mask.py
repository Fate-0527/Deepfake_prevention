# -*- coding: utf-8 -*-
"""Face-parsing mask via SegFormer(MiT-B5, CelebAMask-HQ). Extract identity classes, project to
the 148x112 VAE latent grid -> face_mask_segformer_lm.npy, and save a class-overlay preview.
CelebAMask-HQ label ids: 0 bg,1 skin,2 nose,3 eyeg,4 l_eye,5 r_eye,6 l_brow,7 r_brow,8 l_ear,
9 r_ear,10 mouth,11 u_lip,12 l_lip,13 hair,14 hat,15 earr,16 neck_l,17 neck,18 cloth."""
import os, numpy as np, torch
from PIL import Image
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
DEV="cuda:0" if torch.cuda.is_available() else "cpu"
IDENTITY={1,2,4,5,6,7,10,11,12}   # skin,nose,eyes,brows,mouth,lips  (신원 핵심; 머리카락/귀/목 제외)
vw,vh=896,1184; Lh,Lw=vh//8,vw//8

proc=SegformerImageProcessor.from_pretrained("jonathandinu/face-parsing")
model=SegformerForSemanticSegmentation.from_pretrained("jonathandinu/face-parsing").to(DEV).eval()

src=Image.open(ROOT+"data/source.webp").convert("RGB").resize((vw,vh))
# --- 얼굴 파싱 모델은 crop된 얼굴을 기대 → 랜드마크로 먼저 크롭 ---
kps=np.load(ROOT+"data/source_kps_vae.npy")
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
cx0=int(max(0,x0-1.4*fw)); cx1=int(min(vw,x1+1.4*fw))
cy0=int(max(0,y0-1.8*fh)); cy1=int(min(vh,y1+1.8*fh))          # 얼굴 넉넉히 감싸는 crop
crop=src.crop((cx0,cy0,cx1,cy1))
inp=proc(images=crop,return_tensors="pt").to(DEV)
with torch.no_grad():
    logits=model(**inp).logits
segc=torch.nn.functional.interpolate(logits,size=(cy1-cy0,cx1-cx0),mode="bilinear",align_corners=False)[0].argmax(0).cpu().numpy()
seg=np.zeros((vh,vw),np.int64); seg[cy0:cy1,cx0:cx1]=segc       # crop 결과를 전체 좌표에 되돌림

idmask=np.isin(seg,list(IDENTITY))                               # (vh,vw) 픽셀 마스크
# project to latent grid: cell True if >=50% of its 8x8 pixels are identity
cell=idmask.reshape(Lh,8,Lw,8).mean(axis=(1,3))
lm=cell>=0.5
np.save(ROOT+"data/face_mask_segformer_lm.npy", lm)
print(f"SegFormer 신원마스크: 픽셀 {idmask.mean()*100:.1f}%  → latent {int(lm.sum())}/{Lh*Lw}칸 ({lm.mean()*100:.1f}%)")

# preview overlay
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
fig,ax=plt.subplots(1,3,figsize=(13,5.6)); fig.patch.set_facecolor("white")
ax[0].imshow(src); ax[0].set_title("원본",fontproperties=FB,fontsize=12)
ax[1].imshow(seg,cmap="tab20"); ax[1].set_title("SegFormer 19-class 파싱",fontproperties=FB,fontsize=12)
ov=np.array(src).copy(); ov[idmask]=(ov[idmask]*0.4+np.array([150,60,160])*0.6).astype(np.uint8)
ax[2].imshow(ov); ax[2].set_title(f"신원 부위 마스크\n(피부·눈·눈썹·코·입술 = {int(lm.sum())} latent칸)",fontproperties=FB,fontsize=12)
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(ROOT+"target_preserve/segformer_parse.png",dpi=120,bbox_inches="tight")
print("saved segformer_parse.png")
