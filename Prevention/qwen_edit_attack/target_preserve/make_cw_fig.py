# -*- coding: utf-8 -*-
"""TRUE CW figure: source -> noise-injected image -> amplified delta -> swap outputs."""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
OUTD=os.path.join(HERE,"outputs"); PROTD=os.path.join(HERE,"protected")
ism={r[0]:r[1] for r in list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:]}

src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
x=np.asarray(src.resize((vw,vh)),dtype=np.float64)/255.
xp=np.asarray(Image.open(os.path.join(PROTD,"protect_cw_tau-0.10.png")).convert("RGB"),dtype=np.float64)/255.
d=xp-x
L2=np.sqrt((d**2).sum()); LINF=np.abs(d).max()*255; RMS=np.sqrt((d**2).mean())*255
AMP=8
dv=np.clip(0.5+d*AMP,0,1)

GREEN="#1f8a5b"; RED="#c0392b"; NAVY="#1f3b57"; PUR="#6a4c93"
tiles=[
 ("① 원본 소스  x", x, "보호 전 (Rihanna)", NAVY),
 ("② CW 노이즈 주입 후  x′", xp, f"L2={L2:.1f}  Linf={LINF:.0f}/255  RMS={RMS:.2f}/255", PUR),
 (f"③ 노이즈 δ = x′−x  (×{AMP} 증폭)", dv, "얼굴에만 집중 — 배경/모피는 깨끗", PUR),
 ("④ 무보호 스왑 출력", np.asarray(Image.open(os.path.join(OUTD,"baseline_clean.png")).convert("RGB"))/255.,
    f"ISM_src={ism.get('baseline_clean.png','-')}  → 피해자 얼굴 나옴", RED),
 ("⑤ CW 보호 스왑 출력", np.asarray(Image.open(os.path.join(OUTD,"swap_protect_cw_tau-0.10.png")).convert("RGB"))/255.,
    f"ISM_src={ism.get('swap_protect_cw_tau-0.10.png','-')}  → 딴사람 (<0.30)", GREEN),
]
n=len(tiles); fig,axes=plt.subplots(1,n,figsize=(3.1*n,5.4)); fig.patch.set_facecolor("white")
for ax,(t,img,sub,col) in zip(axes,tiles):
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(t,fontproperties=FB,fontsize=12,color=col,pad=6)
    ax.set_xlabel(sub,fontproperties=F,fontsize=10,color=col)
    for sp in ax.spines.values(): sp.set_color(col); sp.set_linewidth(3)
fig.suptitle("진짜 CW-L2 (ε 없음): 최소노름 노이즈 주입 → 스왑 무력화",fontproperties=FB,fontsize=16,color=NAVY,y=1.02)
fig.tight_layout(); out=os.path.join(HERE,"cw_result.png"); fig.savefig(out,dpi=125,bbox_inches="tight"); print("saved",out)
