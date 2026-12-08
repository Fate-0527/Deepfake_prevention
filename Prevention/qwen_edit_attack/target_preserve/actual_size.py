# -*- coding: utf-8 -*-
"""Show the protected images at ACTUAL resolution, no crop, no amplification —
so the real (in)visibility of the CW noise is honest. Saves at native pixel size too."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
PROTD=os.path.join(HERE,"protected")
VW,VH=896,1184
x=np.asarray(Image.open(ROOT+"data/source.webp").convert("RGB").resize((VW,VH)),dtype=np.float64)/255.

COLS=[("원본 (보호 전)", None, "#22303f"),
      ("(A) bbox CW  τ=−0.3", "protect_cw_tau-0.30.png", "#c1483a"),
      ("(B) ArcFace CW  τ=−0.3", "protect_cw_tau-0.30_arcface.png", "#1f7a8c")]
n=len(COLS)
fig,axes=plt.subplots(1,n,figsize=(4.6*n,7.4)); fig.patch.set_facecolor("white")
for ax,(lab,pf,col) in zip(axes,COLS):
    if pf is None: img=x; sub="δ 없음"
    else:
        img=np.asarray(Image.open(os.path.join(PROTD,pf)).convert("RGB"),dtype=np.float64)/255.
        d=img-x; p50=np.percentile(np.abs(d)*255,50); rms=np.sqrt(((d*255)**2).mean())
        sub=f"median|δ|={p50:.0f}/255  RMS={rms:.1f}/255"
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(lab,fontproperties=FB,fontsize=14,color=col,pad=8)
    ax.set_xlabel(sub,fontproperties=F,fontsize=11,color=col)
    for s in ax.spines.values(): s.set_color(col); s.set_linewidth(2.6)
fig.suptitle("실제 해상도 그대로 (896×1184, 확대·증폭 없음) — 노이즈가 실제로 얼마나 보이나",
             fontproperties=FB,fontsize=15,color="#22303f",y=1.0)
fig.tight_layout()
out=os.path.join(HERE,"actual_size.png"); fig.savefig(out,dpi=125,bbox_inches="tight",facecolor="white"); print("saved",out)

# also copy the two protected pngs verbatim for 1:1 pixel inspection
for pf in ("protect_cw_tau-0.30.png","protect_cw_tau-0.30_arcface.png"):
    Image.open(os.path.join(PROTD,pf)).save(os.path.join(HERE,"view_"+pf))
print("also saved view_*.png (1:1 pixels)")
