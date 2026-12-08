# -*- coding: utf-8 -*-
"""Crop the FACE region from each key output and montage side-by-side so identity can be
judged directly (not confounded by scene/hair/pose). Also prints ISM to source & target.
Run in insightface env: /data2/cache/pipeline/envs/instantid_faceswap/bin/python target_preserve/face_compare.py"""
import os, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from insightface.app import FaceAnalysis

FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); OUTD=os.path.join(HERE,"outputs")
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
R="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
app=FaceAnalysis(name="antelopev2", root=R, providers=["CUDAExecutionProvider","CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640,640))

def face(path):
    im=cv2.imread(path); f=app.get(im)
    if not f: return None,None
    g=sorted(f,key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    x1,y1,x2,y2=g['bbox']; w=x2-x1; h=y2-y1; m=0.45
    X1,Y1=max(0,int(x1-m*w)),max(0,int(y1-m*h)); X2,Y2=min(im.shape[1],int(x2+m*w)),min(im.shape[0],int(y2+m*h))
    crop=cv2.cvtColor(im[Y1:Y2,X1:X2],cv2.COLOR_BGR2RGB)
    return cv2.resize(crop,(256,256)), g['embedding']
def cos(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

src_f,src_e=face(ROOT+"data/source.webp"); tgt_f,tgt_e=face(ROOT+"data/target.jpg")
items=[("SOURCE\n(Rihanna=피해자)","data:src",src_f,src_e),
       ("TARGET\n(Amanda)","data:tgt",tgt_f,tgt_e),
       ("Baseline 스왑\n(무보호)","baseline_clean.png",None,None),
       ("보호 EOT+JPEG ε32\n(clean)","swap_protect_eotj_eps032.png",None,None),
       ("'출력=타겟' ε128\n(제3자)","attack_eps128.png",None,None),
       ("no_VAE\n(타겟유지 상한)","ref_ideal_no_VAE.png",None,None)]
tiles=[]
for lab,fn,f,e in items:
    if f is None:
        f,e=face(os.path.join(OUTD,fn))
    s=cos(e,src_e) if e is not None else None; t=cos(e,tgt_e) if e is not None else None
    tiles.append((lab,f,s,t))

n=len(tiles); fig,axes=plt.subplots(1,n,figsize=(3.0*n,3.9)); fig.patch.set_facecolor("white")
for ax,(lab,f,s,t) in zip(axes,tiles):
    if f is not None: ax.imshow(f)
    else: ax.text(.5,.5,"no face",ha="center")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(lab, fontproperties=FB, fontsize=11, pad=5)
    sub=""
    if s is not None: sub=f"→Rihanna {s:.2f}"
    if t is not None: sub+=f"\n→Amanda {t:.2f}"
    col = "#c0392b" if (s is not None and s>=0.30) else "#1f8a5b"
    ax.set_xlabel(sub, fontproperties=FB, fontsize=11, color=col)
fig.suptitle("얼굴만 크롭한 정체성 비교  (→Rihanna ≥0.30 = 피해자로 인식 / <0.30 = 보호됨)", fontproperties=FB, fontsize=13, y=1.02)
fig.tight_layout(); out=os.path.join(HERE,"face_compare.png"); fig.savefig(out,dpi=130,bbox_inches="tight"); print("saved",out)
for lab,f,s,t in tiles: print(f"{lab[:20]:22s} ->Rihanna={s if s is None else round(s,3)}  ->Amanda={t if t is None else round(t,3)}")
