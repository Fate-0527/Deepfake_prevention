# -*- coding: utf-8 -*-
"""Qwen-Image-Edit generation pipeline diagram (no attack) — how it makes an image."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

F  = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")

NAVY="#1f3b57"; VLM="#5b4b8a"; VAE="#1f8a70"; NOISE="#7a7f87"; ACC="#c0392b"; INK="#222222"

fig=plt.figure(figsize=(15,8.6)); fig.patch.set_facecolor("white")
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")

def box(x,y,w,h,title,sub="",fc="#ffffff",ec=NAVY,tc=INK,fs=12,fsb=13):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.6,rounding_size=1.4",
                 linewidth=2, edgecolor=ec, facecolor=fc))
    ax.text(x+w/2, y+h*(0.62 if sub else 0.5), title, fontproperties=FB, fontsize=fsb,
            color=tc, ha="center", va="center")
    if sub:
        ax.text(x+w/2, y+h*0.28, sub, fontproperties=F, fontsize=fs, color=tc, ha="center", va="center")

def arrow(x1,y1,x2,y2,color=NAVY,lw=2.2,style="-|>"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle=style, mutation_scale=18,
                 lw=lw, color=color, shrinkA=2, shrinkB=2))

def tint(hexc, a=0.10):
    import matplotlib.colors as mc
    r,g,b=mc.to_rgb(hexc); return (r+(1-r)*(1-a), g+(1-g)*(1-a), b+(1-b)*(1-a))

ax.text(50, 96, "Qwen-Image-Edit : 이미지 생성 파이프라인", fontproperties=FB, fontsize=20, color=NAVY, ha="center")

# 1. Input
box(2, 44, 13, 16, "입력", "[타겟, 소스]\n+ 텍스트 프롬프트", fc=tint(NAVY), ec=NAVY, fsb=14)

# 2. Preprocess
box(19, 44, 13, 16, "전처리", "종횡비 유지\n두 규격으로 리사이즈", fc="#f2f4f7", ec=NOISE)

# 3a. VLM path (top)
box(37, 70, 20, 15, "VLM 경로", "encode_prompt (Qwen2.5-VL)\n텍스트+이미지 패치 융합", fc=tint(VLM), ec=VLM, tc=VLM, fs=11)
box(61, 71, 15, 13, "prompt_embeds", "의미 토큰\n(의상·스타일·지시)", fc="#ffffff", ec=VLM, tc=VLM, fs=10.5, fsb=12)

# 3b. VAE path (mid)
box(37, 47, 20, 15, "VAE 경로", "VAE 8배압축 + 패킹\n(고해상 외형 보존)", fc=tint(VAE), ec=VAE, tc=VAE, fs=11)
box(61, 48, 15, 13, "image_latents", "[타겟 | 소스] 토큰\n(얼굴·외형)", fc="#ffffff", ec=VAE, tc=VAE, fs=10.5, fsb=12)

# 3c. Noise (bottom)
box(37, 26, 20, 13, "랜덤 노이즈", "latents 초기화\n(생성될 실체)", fc=tint(NOISE), ec=NOISE, tc=INK, fs=11)

# 4. Denoising loop
box(80, 33, 16.5, 40, "", "", fc=tint(NAVY,0.14), ec=NAVY)
ax.text(88.25, 69.5, "디노이징 루프", fontproperties=FB, fontsize=15, color=NAVY, ha="center")
ax.text(88.25, 65, "× 40 step (flow matching)", fontproperties=FB, fontsize=10.5, color=NAVY, ha="center")
ax.text(88.25, 59.5, "Transformer (MMDiT)", fontproperties=FB, fontsize=12, color=INK, ha="center")
ax.text(88.25, 53.5, "self-attn ← image_latents", fontproperties=F, fontsize=10.5, color=VAE, ha="center")
ax.text(88.25, 50.4, "(얼굴/외형 복원)", fontproperties=F, fontsize=9.5, color=VAE, ha="center")
ax.text(88.25, 45.5, "cross-attn ← prompt_embeds", fontproperties=F, fontsize=10.5, color=VLM, ha="center")
ax.text(88.25, 42.4, "(의상/의미 반영)", fontproperties=F, fontsize=9.5, color=VLM, ha="center")
ax.text(88.25, 37.5, "→ latents 갱신", fontproperties=FB, fontsize=10.5, color=NAVY, ha="center")
# loop-back arc
ax.add_patch(FancyArrowPatch((81.5,35),(81.5,71), connectionstyle="arc3,rad=-0.55",
             arrowstyle="-|>", mutation_scale=15, lw=1.8, color=NAVY, linestyle=(0,(4,2))))

# 5. Decode + Output (below loop)
box(76, 8, 24, 15, "VAE decode", "잠재 → 픽셀 복원", fc=tint(ACC), ec=ACC, tc=ACC, fsb=13)

# ---- arrows ----
arrow(15,52, 19,52)                       # input -> preprocess
arrow(32,54, 37,77, VLM)                  # preprocess -> VLM
arrow(32,52, 37,54, VAE)                  # preprocess -> VAE
arrow(57,77, 61,77, VLM)                  # VLM -> prompt_embeds
arrow(57,54, 61,54, VAE)                  # VAE -> image_latents
arrow(76,77, 80,64, VLM)                  # prompt_embeds -> loop
arrow(76,54, 80,55, VAE)                  # image_latents -> loop
arrow(57,32, 80,45, NOISE)                # noise -> loop
arrow(88.25,33, 88.25,23, ACC)            # loop -> decode
arrow(76,15, 22,15, ACC)                  # decode -> output(left)
box(2, 8, 18, 15, "출력 이미지", "생성 완료", fc=tint(ACC), ec=ACC, tc=ACC, fsb=14)

fig.savefig("/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/results/qwen_pipeline_diagram.png",
            dpi=130, bbox_inches="tight")
print("saved qwen_edit_attack/results/qwen_pipeline_diagram.png")
