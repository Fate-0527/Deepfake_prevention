# -*- coding: utf-8 -*-
"""Side-by-side: PGD vs CW noise-injected images (top) and their amplified delta (bottom)."""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
PROTD=os.path.join(HERE,"protected")
ism={r[0]:r[1] for r in list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:]}
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
x=np.asarray(src.resize((vw,vh)),dtype=np.float64)/255.
AMP=8
NAVY="#1f3b57"; ORANGE="#d98324"; GREEN="#1f8a5b"; PUR="#6a4c93"

COLS=[("원본 소스 x", None, None, NAVY),
      ("PGD-L∞  ε16 (EOT 없음)","protect_eps016.png","swap_protect_eps016.png",ORANGE),
      ("PGD-L∞  ε32 (EOT+JPEG)","protect_eotj_eps032.png","swap_protect_eotj_eps032.png",GREEN),
      ("진짜 CW-L2  τ=−0.1","protect_cw_tau-0.10.png","swap_protect_cw_tau-0.10.png",PUR)]
n=len(COLS)
fig,axes=plt.subplots(2,n,figsize=(3.3*n,8.6)); fig.patch.set_facecolor("white")
for j,(lab,pf,sf,col) in enumerate(COLS):
    if pf is None:
        xp=x; d=None; stat="보호 전"
    else:
        xp=np.asarray(Image.open(os.path.join(PROTD,pf)).convert("RGB"),dtype=np.float64)/255.
        d=xp-x
        l2=np.sqrt((d**2).sum()); linf=np.abs(d).max()*255; rms=np.sqrt((d**2).mean())*255
        stat=f"L2={l2:.1f}  Linf={linf:.0f}  RMS={rms:.2f}\nISM_src={ism.get(sf,'-')}"
    axes[0,j].imshow(xp); axes[0,j].set_title(lab,fontproperties=FB,fontsize=12.5,color=col,pad=6)
    axes[0,j].set_xlabel(stat,fontproperties=F,fontsize=10,color=col)
    if d is None: axes[1,j].text(.5,.5,"(δ 없음)",ha="center",va="center",fontproperties=F,fontsize=12,color="#999"); axes[1,j].set_facecolor("#f5f5f5")
    else: axes[1,j].imshow(np.clip(0.5+d*AMP,0,1))
    for i in (0,1):
        axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
        for sp in axes[i,j].spines.values(): sp.set_color(col); sp.set_linewidth(3)
axes[0,0].set_ylabel("노이즈 주입 후  x′",fontproperties=FB,fontsize=13)
axes[1,0].set_ylabel(f"노이즈 δ  (×{AMP} 증폭)",fontproperties=FB,fontsize=13)
fig.suptitle("PGD vs 진짜 CW : 주입된 노이즈 구조 비교",fontproperties=FB,fontsize=17,color=NAVY,y=1.0)
fig.tight_layout(); out=os.path.join(HERE,"noise_compare.png"); fig.savefig(out,dpi=125,bbox_inches="tight"); print("saved",out)
