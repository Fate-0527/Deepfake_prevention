import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""Comparison grid of attack results with ISM labels (like cmp_ablation)."""
import os, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
from insightface.app import FaceAnalysis

FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
app=FaceAnalysis(name="antelopev2", root="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap",
                 providers=["CUDAExecutionProvider","CPUExecutionProvider"]); app.prepare(ctx_id=0, det_size=(640,640))
def emb(p):
    im=cv2.imread(p); f=app.get(im)
    return None if not f else sorted(f,key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']
def cos(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
src=emb("data/source.webp")

panels=[("소스 (보호대상)","data/source.webp",None),
        ("clean swap","results/result_clean.png",None),
        ("VAE 공격","results/result_protected_vae.png",None),
        ("VAE+ArcFace 공격","results/result_protected_arc.png",None)]
def load(p,s=380):
    im=Image.open(p).convert("RGB"); return im.resize((s,int(s*im.size[1]/im.size[0])))

fig,ax=plt.subplots(1,4,figsize=(17,6))
for i,(name,p,_) in enumerate(panels):
    ax[i].imshow(load(p)); ax[i].axis("off")
    title=name
    if i>0:
        e=emb(p); ism = "no face" if e is None else f"{cos(e,src):.3f}"
        title=f"{name}\nISM vs 소스 = {ism}"
    ax[i].set_title(title, fontproperties=FB, fontsize=13)
fig.suptitle("Qwen headswap 보호 공격 비교 (ISM 낮을수록 보호 성공)", fontproperties=FB, fontsize=17)
fig.tight_layout(rect=[0,0,1,0.94])
os.makedirs("results",exist_ok=True)
fig.savefig("results/cmp_attacks.png", dpi=110); print("saved results/cmp_attacks.png")
