# -*- coding: utf-8 -*-
"""Mechanism diagram: which encoder does the source image reach, per model (coupled vs decoupled)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties
import matplotlib.colors as mc

F=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
NAVY="#1f3b57"; GREEN="#1f8a70"; RED="#c0392b"; INK="#222"; GREY="#7a7f87"
def tint(h,a=0.12):
    r,g,b=mc.to_rgb(h); return (r+(1-r)*(1-a),g+(1-g)*(1-a),b+(1-b)*(1-a))

# model, coupled, vae_fn, sem_name, sem_fn, sees_image_note
lanes=[
 ("Qwen-Image-Edit 2511/2509", True,  "prepare_latents → VAE", "Qwen2.5-VL", "encode_prompt(image=…)", "이미지 패치 융합"),
 ("Step1X-Edit",               True,  "ae.encode(ref)",        "Qwen2.5-VL", "llm_encoder(prompt, ref_image)", "이미지+지시 함께"),
 ("OmniGen2",                  False, "prepare_image → VAE",   "Qwen2.5 (텍스트전용)", "encode_prompt(prompt)", "이미지 안 봄"),
 ("FLUX.1-Kontext",            False, "_encode_vae_image",     "T5 + CLIP", "text_encoder(text_ids)", "이미지 안 봄"),
 ("InstructPix2Pix",           False, "VAE + latent concat",   "CLIP text", "text encoder", "이미지 안 봄"),
]
n=len(lanes); LH=19  # lane height
fig=plt.figure(figsize=(13.5, 1.15*n+2.2)); fig.patch.set_facecolor("white")
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,LH*n+16); ax.axis("off")
ax.text(50, LH*n+11, "모델별 매커니즘: 소스 이미지가 어느 인코더로 가는가", fontproperties=FB, fontsize=19, color=NAVY, ha="center")
ax.text(50, LH*n+5.5, "■ coupled(초록): 이미지→VAE + VLM(둘 다)   ■ decoupled(빨강): 이미지→VAE만, 의미인코더는 텍스트만",
        fontproperties=F, fontsize=12, color=INK, ha="center")

def box(x,y,w,h,title,sub,ec,fc="#ffffff",tc=INK,fs=11,fsb=11.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.1",lw=1.8,edgecolor=ec,facecolor=fc))
    ax.text(x+w/2,y+h*(0.66 if sub else 0.5),title,fontproperties=FB,fontsize=fsb,color=tc,ha="center",va="center")
    if sub: ax.text(x+w/2,y+h*0.28,sub,fontproperties=F,fontsize=fs,color=tc,ha="center",va="center")
def arr(x1,y1,x2,y2,c,ls="-",lw=2.0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=15,lw=lw,color=c,linestyle=ls,shrinkA=1,shrinkB=1))

for i,(name,coup,vae_fn,sem,sem_fn,note) in enumerate(lanes):
    y0=(n-1-i)*LH+2
    ax.add_patch(FancyBboxPatch((1.5,y0),97,LH-3,boxstyle="round,pad=0.3,rounding_size=1.2",lw=0,
                 facecolor=tint(GREEN if coup else RED, 0.09)))
    ax.text(3.5, y0+LH-4.5, name, fontproperties=FB, fontsize=12.5, color=GREEN if coup else RED, va="center")
    ax.text(3.5, y0+2.2, "coupled" if coup else "decoupled", fontproperties=FB, fontsize=9.5, color=GREEN if coup else RED, va="center")
    cy=y0+(LH-3)/2
    # nodes
    box(23, cy+1.5, 12, 6, "소스 이미지", "", NAVY, fc="#eef2f6", fsb=11)
    box(23, cy-7.5, 12, 6, "프롬프트", "", GREY, fc="#f2f4f7", fsb=11)
    # VAE box (always gets image)
    box(45, cy+1.2, 20, 6.5, "VAE (외형)", vae_fn, GREEN, fc=tint(GREEN), tc=GREEN, fs=8.5, fsb=11)
    # semantic box
    box(45, cy-8.2, 20, 6.5, sem, sem_fn, (GREEN if coup else RED), fc=tint(GREEN if coup else RED), tc=(GREEN if coup else RED), fs=8.0, fsb=10.5)
    # arrows: image->VAE (always)
    arr(35, cy+4.5, 45, cy+4.5, GREEN)
    # image->semantic (coupled=solid green, decoupled=red dashed + X)
    if coup:
        arr(35, cy+2.5, 45, cy-3.5, GREEN)
        ax.text(41, cy-1.2, "이미지도\n"+note, fontproperties=F, fontsize=7.5, color=GREEN, ha="center", va="center")
    else:
        arr(35, cy+2.5, 44, cy-3.5, RED, ls=(0,(3,2)), lw=1.5)
        ax.text(40, cy-0.5, "✗ "+note, fontproperties=FB, fontsize=8, color=RED, ha="center", va="center")
    arr(35, cy-4.5, 45, cy-5.0, GREY)   # prompt->semantic
    # merge into transformer
    box(72, cy-3.5, 15, 9, "Transformer", "융합·디노이즈", NAVY, fc=tint(NAVY,0.1), fsb=11, fs=8.5)
    arr(65, cy+4.5, 72, cy+1.5, GREEN)
    arr(65, cy-5.0, 72, cy-1.5, GREEN if coup else RED)
    box(89, cy-1.5, 9, 6, "출력", "", NAVY, fc="#eef2f6", fsb=11)
    arr(87, cy+1.0, 89, cy+1.5, NAVY)

fig.savefig("/data2/deepfake/DeepFake_Prevention/Prevention/cross_model_ablation/results/mechanism_diagram.png",
            dpi=125, bbox_inches="tight")
print("saved mechanism_diagram.png")
