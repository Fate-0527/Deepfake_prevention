# -*- coding: utf-8 -*-
"""CW noise-injection diagram: clean dataflow (left) + the margin saturation that makes it CW (right)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
INK="#22303f"; MUTE="#8b95a1"; PUR="#6a4c93"; TEAL="#1f7a8c"; RED="#c1483a"; AMB="#d98324"; BG="#f7f8fa"

fig=plt.figure(figsize=(16.5,8.2)); fig.patch.set_facecolor("white")
axL=fig.add_axes([0.015,0.03,0.60,0.88]); axL.set_xlim(0,100); axL.set_ylim(0,100); axL.axis("off")
axR=fig.add_axes([0.685,0.16,0.295,0.62])

# ---------------- LEFT: dataflow ----------------
axL.text(50,97,"CW 노이즈 주입 흐름",fontproperties=FB,fontsize=17,color=INK,ha="center")

def box(x,y,w,h,t,s,ec,fc="white",fs=9.5,fsb=11.5,tc=None):
    tc=tc or ec
    axL.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.45,rounding_size=1.6",
                  lw=1.9,edgecolor=ec,facecolor=fc))
    axL.text(x+w/2,y+h*(0.62 if s else 0.5),t,fontproperties=FB,fontsize=fsb,color=tc,ha="center",va="center")
    if s: axL.text(x+w/2,y+h*0.26,s,fontproperties=F,fontsize=fs,color=MUTE,ha="center",va="center")
def ar(x1,y1,x2,y2,c=INK,ls="-",lw=1.9,rad=0.0):
    axL.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=14,lw=lw,
                  color=c,linestyle=ls,shrinkA=3,shrinkB=3,connectionstyle=f"arc3,rad={rad}"))

# noise construction (top)
box(3,79,17,11,"w","자유 변수 · 학습대상",PUR,fc="#f3eefb",fsb=13)
box(27,79,16,11,"tanh(·)","→ (−1, 1)",MUTE,fc=BG)
box(50,79,18,11,"½·(·+1)","→ (0, 1)  이미지 박스",MUTE,fc=BG)
box(75,79,22,11,"x′","보호 이미지",TEAL,fc="#e9f4f6",fsb=13)
for a,b in [(20,27),(43,50),(68,75)]: ar(a,84.5,b,84.5,MUTE)
axL.text(50,93.5,"δ 에 예산(ε) 제약 없음 — tanh 는 이미지를 [0,1]에 가두는 용도",
         fontproperties=FB,fontsize=10.5,color=PUR,ha="center")

# delta
box(75,62,22,10,"δ = x′ − x","크기는 손실이 결정",AMB,fc="#fdf3e6",fsb=12)
ar(86,79,86,72,TEAL)

# two encoder paths
box(30,44,22,10,"E  ( VAE 인코더 )","고정 · fp32",TEAL,fc="#e9f4f6",fs=9,fsb=11)
box(30,26,22,10,"E  ( VAE 인코더 )","고정 · 동일",MUTE,fc=BG,fs=9,fsb=11)
box(3,26,17,10,"x_src","원본 소스",MUTE,fc=BG,fsb=12)
ar(75,82,52,50,TEAL,rad=0.12)          # x' -> E (top)
ar(20,31,30,31,MUTE)                    # x_src -> E (bottom)
box(58,44,20,10,"φ(x′)","얼굴영역 latent",TEAL,fc="#e9f4f6",fs=9,fsb=11)
box(58,26,20,10,"φ_src","상수 기준",MUTE,fc=BG,fs=9,fsb=11)
ar(52,49,58,49,TEAL); ar(52,31,58,31,MUTE)

# cosine
box(84,35,13,10,"cos","s ∈ [−1,1]",RED,fc="#fbecea",fsb=12)
ar(78,49,88,45,TEAL); ar(78,31,88,35,MUTE)

# margin + loss
box(56,8,41,11,"f = max( s − τ , −κ )","MARGIN — 목표 달성하면 여기서 포화",RED,fc="#fbecea",fs=9.5,fsb=13)
ar(90,35,80,19,RED)
box(3,8,44,11,"L = ‖δ‖²  +  c · f","최소화  (‖δ‖² = L2 노름 제곱)",INK,fc="#eef1f4",fs=9.5,fsb=14)
ar(56,13.5,47,13.5,RED); ar(86,62,25,19,AMB,ls=(0,(4,2)),rad=-0.18)

# feedback
ar(3,13,3,79,PUR,ls=(0,(5,3)),lw=2.1,rad=0.42)
axL.text(9,58,"∇w L → Adam\n(w 갱신, 반복)",fontproperties=FB,fontsize=10.5,color=PUR,ha="left",va="center")

# ---------------- RIGHT: margin plot ----------------
TAU,KAP=-0.3,0.05
s=np.linspace(-1,1,600); f=np.maximum(s-TAU,-KAP)
axR.axhspan(-0.12,-KAP,xmin=0,xmax=(TAU-KAP+1)/2,color="#e9f4f6",zorder=0)
axR.plot(s,f,color=RED,lw=3,zorder=3)
axR.axvline(TAU,ls=":",color=MUTE,lw=1.4); axR.axvline(TAU-KAP,ls=":",color=TEAL,lw=1.4)
axR.axhline(0,color=MUTE,lw=0.8)
axR.plot([1],[1-TAU],"o",color=RED,ms=8,zorder=4)
axR.annotate("시작: δ=0 → s=1\n(코사인 최대점 = 평탄면)",(1,1-TAU),xytext=(-8,-6),textcoords="offset points",
             ha="right",va="top",fontproperties=F,fontsize=9.5,color=INK)
axR.annotate("s = τ  성공",(TAU,0),xytext=(10,26),textcoords="offset points",fontproperties=FB,fontsize=10,color=INK,
             arrowprops=dict(arrowstyle="->",color=MUTE,lw=1.2))
axR.annotate("s ≤ τ−κ : f = −κ 상수\n∂f/∂s = 0  → 히터 OFF\n‖δ‖² 만 남아 δ 축소 ★",(-0.62,-KAP),
             xytext=(14,86),textcoords="offset points",fontproperties=FB,fontsize=10,color=TEAL,
             arrowprops=dict(arrowstyle="->",color=TEAL,lw=1.4,connectionstyle="arc3,rad=-0.2"))
axR.annotate("기울기 1\n(s를 밀어냄)",(0.35,0.35-TAU),xytext=(-64,4),textcoords="offset points",
             fontproperties=F,fontsize=9.5,color=RED,arrowprops=dict(arrowstyle="->",color=RED,lw=1.2))
axR.set_xlabel("s = cos( φ(x′), φ_src )   ← 소스와의 얼굴 유사도",fontproperties=F,fontsize=11)
axR.set_ylabel("f  (적대항)",fontproperties=F,fontsize=11)
axR.set_title("margin 이 CW 를 만든다  (τ=−0.3, κ=0.05)",fontproperties=FB,fontsize=13,color=INK,pad=10)
axR.set_ylim(-0.12,1.45); axR.set_xlim(-1,1); axR.grid(alpha=.2)
for sp in ("top","right"): axR.spines[sp].set_visible(False)

out="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/target_preserve/cw_diagram.png"
fig.savefig(out,dpi=125,bbox_inches="tight",facecolor="white"); print("saved",out)
