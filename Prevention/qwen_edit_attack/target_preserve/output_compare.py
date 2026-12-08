# -*- coding: utf-8 -*-
"""Compare the SYNTHESIZED SWAP OUTPUTS across protection methods (PGD vs CW).
Top row = full swap output, bottom row = face crop, labelled with ISM->source.
Run (GPU1): CUDA_VISIBLE_DEVICES=1 /data2/cache/pipeline/envs/instantid_faceswap/bin/python target_preserve/output_compare.py"""
import os, csv, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from insightface.app import FaceAnalysis

FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); OUTD=os.path.join(HERE,"outputs")
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
R="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
app=FaceAnalysis(name="antelopev2", root=R, providers=["CUDAExecutionProvider","CPUExecutionProvider"]); app.prepare(ctx_id=0, det_size=(640,640))
def load(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
def facecrop(p):
    im=cv2.imread(p); f=app.get(im)
    if not f: return None,None
    g=sorted(f,key=lambda z:(z['bbox'][2]-z['bbox'][0])*(z['bbox'][3]-z['bbox'][1]))[-1]
    x1,y1,x2,y2=g['bbox']; w=x2-x1; h=y2-y1; m=0.45
    X1,Y1=max(0,int(x1-m*w)),max(0,int(y1-m*h)); X2,Y2=min(im.shape[1],int(x2+m*w)),min(im.shape[0],int(y2+m*h))
    return cv2.resize(cv2.cvtColor(im[Y1:Y2,X1:X2],cv2.COLOR_BGR2RGB),(256,256)), g['embedding']
def cos(a,b): return None if (a is None or b is None) else float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
_,se=facecrop(ROOT+"data/source.webp")

GREY="#1f3b57"; RED="#c0392b"; ORANGE="#d98324"; GREEN="#1f8a5b"; PUR="#6a4c93"; DPUR="#4b2f6e"
COLS=[("SOURCE\n(피해자 Rihanna)", ROOT+"data/source.webp", GREY, ""),
      ("Baseline 스왑\n(무보호)", os.path.join(OUTD,"baseline_clean.png"), RED, ""),
      ("PGD-L∞ ε16\n(EOT 없음)", os.path.join(OUTD,"swap_protect_eps016.png"), ORANGE, "p50=12"),
      ("PGD-EOTJ ε32", os.path.join(OUTD,"swap_protect_eotj_eps032.png"), GREEN, "p50=21"),
      ("진짜 CW-L2 τ=−0.3\n(EOT 없음)", os.path.join(OUTD,"swap_protect_cw_tau-0.30.png"), PUR, "p50=12"),
      ("CW+EOT τ=−0.3\n(최종)", os.path.join(OUTD,"swap_protect_cweot_tau-0.30.png"), DPUR, "p50=16")]
n=len(COLS)
fig,axes=plt.subplots(2,n,figsize=(2.85*n,7.9)); fig.patch.set_facecolor("white")
for j,(lab,path,col,extra) in enumerate(COLS):
    full=load(path); crop,emb=facecrop(path); s=cos(emb,se)
    axes[0,j].imshow(full); axes[0,j].set_title(lab,fontproperties=FB,fontsize=11.5,color=col,pad=6)
    if crop is not None: axes[1,j].imshow(crop)
    if j==0: sub="본인 (기준)"
    else:
        tag = "피해자로 인식됨 (≥0.30)" if s>=0.30 else "보호됨 (<0.30)"
        sub=f"ISM→Rihanna {s:.3f}\n{tag}" + (f"   [{extra}]" if extra else "")
    c2 = RED if (j>0 and s>=0.30) else (GREY if j==0 else GREEN)
    axes[1,j].set_xlabel(sub,fontproperties=FB,fontsize=11,color=c2)
    for i in (0,1):
        axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
        for sp in axes[i,j].spines.values(): sp.set_color(col); sp.set_linewidth(3)
axes[0,0].set_ylabel("합성 출력 (전체)",fontproperties=FB,fontsize=13)
axes[1,0].set_ylabel("합성 출력 (얼굴 크롭)",fontproperties=FB,fontsize=13)
fig.suptitle("합성 결과물 비교 — 무보호 vs PGD vs 진짜 CW  (스왑 출력의 얼굴 신원)",fontproperties=FB,fontsize=16,color=GREY,y=1.0)
fig.tight_layout(); out=os.path.join(HERE,"output_compare.png"); fig.savefig(out,dpi=125,bbox_inches="tight"); print("saved",out)
