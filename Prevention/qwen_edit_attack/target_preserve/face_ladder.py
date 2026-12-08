# -*- coding: utf-8 -*-
"""Grid: budget ladder (baseline -> eps32/48/64) showing FULL swap output (top row) and
FACE crop (bottom row) with ISM->Rihanna, so structural identity change is visible.
Run in insightface env: /data2/cache/pipeline/envs/instantid_faceswap/bin/python target_preserve/face_ladder.py"""
import os, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from insightface.app import FaceAnalysis

FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); OUTD=os.path.join(HERE,"outputs")
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
R="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
app=FaceAnalysis(name="antelopev2", root=R, providers=["CUDAExecutionProvider","CPUExecutionProvider"]); app.prepare(ctx_id=0, det_size=(640,640))
def load(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
def facecrop(p):
    im=cv2.imread(p); f=app.get(im)
    if not f: return None,None
    g=sorted(f,key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    x1,y1,x2,y2=g['bbox']; w=x2-x1; h=y2-y1; m=0.45
    X1,Y1=max(0,int(x1-m*w)),max(0,int(y1-m*h)); X2,Y2=min(im.shape[1],int(x2+m*w)),min(im.shape[0],int(y2+m*h))
    return cv2.resize(cv2.cvtColor(im[Y1:Y2,X1:X2],cv2.COLOR_BGR2RGB),(256,256)), g['embedding']

_,src_e=facecrop(ROOT+"data/source.webp")
def cos(a,b): return None if (a is None or b is None) else float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
COLS=[("SOURCE (Rihanna)",ROOT+"data/source.webp","input"),
      ("Baseline (무보호)",os.path.join(OUTD,"baseline_clean.png"),"swap"),
      ("보호 ε32",os.path.join(OUTD,"swap_protect_eotj_eps032.png"),"swap"),
      ("보호 ε48",os.path.join(OUTD,"swap_protect_eotj_eps048.png"),"swap"),
      ("보호 ε64",os.path.join(OUTD,"swap_protect_eotj_eps064.png"),"swap")]
n=len(COLS)
fig,axes=plt.subplots(2,n,figsize=(2.9*n,7.6)); fig.patch.set_facecolor("white")
for j,(lab,path,kind) in enumerate(COLS):
    full=load(path); crop,emb=facecrop(path); s=cos(emb,src_e)
    axes[0,j].imshow(full); axes[0,j].set_title(lab,fontproperties=FB,fontsize=12,pad=5)
    if crop is not None: axes[1,j].imshow(crop)
    col="#c0392b" if (s is not None and s>=0.30) else ("#1f8a5b" if s is not None else "#555")
    tag = "본인" if j==0 else ("피해자 인식 ≥0.30" if (s and s>=0.30) else "보호됨 <0.30")
    axes[1,j].set_xlabel((f"→Rihanna {s:.2f}\n{tag}" if s is not None else "no face"),fontproperties=FB,fontsize=12,color=col)
    for i in (0,1):
        axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
        for sp in axes[i,j].spines.values(): sp.set_color(col); sp.set_linewidth(3)
axes[0,0].set_ylabel("전체 스왑 출력",fontproperties=FB,fontsize=13); axes[1,0].set_ylabel("얼굴 크롭",fontproperties=FB,fontsize=13)
fig.suptitle("예산 사다리: 소스 신원 제거 강도  (ISM→Rihanna: 0.57 → 0.20 → 0.18 → 0.16)",fontproperties=FB,fontsize=15,y=1.0)
fig.tight_layout(); out=os.path.join(HERE,"face_ladder.png"); fig.savefig(out,dpi=125,bbox_inches="tight"); print("saved",out)
