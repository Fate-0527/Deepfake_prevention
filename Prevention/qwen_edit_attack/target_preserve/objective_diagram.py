# -*- coding: utf-8 -*-
"""Diagram of the CW-style protection objective: how the noise is constructed & optimized."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties
import matplotlib.colors as mc

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
NAVY="#1f3b57"; PUR="#6a4c93"; GREEN="#1f8a5b"; RED="#c0392b"; ORANGE="#d98324"; GREY="#7a7f87"; INK="#222"
def tint(h,a=0.14):
    r,g,b=mc.to_rgb(h); return (r+(1-r)*(1-a),g+(1-g)*(1-a),b+(1-b)*(1-a))

fig=plt.figure(figsize=(15,9.2)); fig.patch.set_facecolor("white")
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")

def box(x,y,w,h,title,sub,ec,fc="#ffffff",tc=INK,fs=11,fsb=12.5,lw=2.0):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.5,rounding_size=1.4",lw=lw,edgecolor=ec,facecolor=fc))
    ax.text(x+w/2,y+h*(0.63 if sub else 0.5),title,fontproperties=FB,fontsize=fsb,color=tc,ha="center",va="center")
    if sub: ax.text(x+w/2,y+h*0.27,sub,fontproperties=F,fontsize=fs,color=tc,ha="center",va="center")
def arr(x1,y1,x2,y2,c=INK,ls="-",lw=2.2,style="-|>"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,mutation_scale=17,lw=lw,color=c,linestyle=ls,shrinkA=2,shrinkB=2,connectionstyle="arc3,rad=0"))
def curve(x1,y1,x2,y2,c,rad,lw=2.2,ls="-"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=17,lw=lw,color=c,linestyle=ls,shrinkA=2,shrinkB=2,connectionstyle=f"arc3,rad={rad}"))

ax.text(50,96,"CW-스타일 보호 노이즈: 목적함수 구성 & 최적화 흐름",fontproperties=FB,fontsize=20,color=NAVY,ha="center")

# ---- Row 1: perturbation construction (tanh box-constraint) ----
box(2,78,13,11,"w","학습 변수 (자유)",PUR,fc=tint(PUR),tc=PUR)
box(19,78,14,11,"tanh(·)","∈(−1,1)",GREY,fc=tint(GREY,0.1))
box(37,78,12,11,"× ε","예산 스케일",GREY,fc=tint(GREY,0.1))
box(53,78,12,11,"× M","마스크(얼굴/전체)",GREY,fc=tint(GREY,0.1))
box(70,78,16,11,"δ","|δ| ≤ ε  자동보장",ORANGE,fc=tint(ORANGE),tc=ORANGE,fsb=13)
for x1,x2 in [(15,19),(33,37),(49,53),(65,70)]: arr(x1,83.5,x2,83.5,GREY)
ax.text(43,91.5,"δ = ε · tanh(w) · M      ← tanh 로 박스제약 |δ|≤ε 를 클리핑 없이 보장",fontproperties=FB,fontsize=12,color=ORANGE,ha="center")

# ---- Row 2: adversarial (protected) forward path ----
box(2,55,13,10,"x","소스 이미지",NAVY,fc="#eef2f6")
ax.add_patch(plt.Circle((23,60),2.6,ec=INK,fc="white",lw=2)); ax.text(23,60,"+",fontproperties=FB,fontsize=18,ha="center",va="center")
arr(15,60,20.4,60,INK); arr(78,78,25.6,62,ORANGE,ls=(0,(4,2)),lw=2)   # δ into +
ax.text(30,63.4,"x+δ",fontproperties=F,fontsize=10,color=INK)
box(28,55,14,10,"clamp","[0,1] 로 절단",GREY,fc=tint(GREY,0.1)); arr(25.6,60,28,60,INK)
box(46,55,15,10,"EOT  t(·)","jpeg·resize·blur·noise",GREEN,fc=tint(GREEN),tc=GREEN,fs=9.5); arr(42,60,46,60,INK)
box(65,55,14,10,"VAE 인코더","frozen · fp32",NAVY,fc=tint(NAVY,0.12)); arr(61,60,65,60,INK)
box(83,55,15,10,"faceLat(z_adv)","얼굴영역 latent",NAVY,fc="#eef2f6",fs=9.5); arr(79,60,83,60,INK)
ax.text(53.5,66.8,"보호 경로 (가변)",fontproperties=FB,fontsize=10.5,color=GREEN,ha="center")

# ---- Row 3: frozen reference path ----
box(2,30,13,10,"x_src","소스 (동일)",GREY,fc="#f2f4f7")
box(46,30,15,10,"VAE 인코더","frozen",GREY,fc=tint(GREY,0.1),fs=10); arr(15,35,46,35,GREY)
box(70,30,20,10,"faceLat(z_src)","고정 기준 (상수)",GREY,fc="#f2f4f7",fs=9.5); arr(61,35,70,35,GREY)
ax.text(46,41.6,"기준 경로 (고정)",fontproperties=FB,fontsize=10.5,color=GREY,ha="center")

# ---- cosine + loss ----
box(83,41.5,15,9.5,"cos","코사인 유사도",RED,fc=tint(RED),tc=RED)
arr(90.5,55,90.5,51,NAVY)         # faceLat(z_adv) down into cos
arr(88,40,89,50.5,GREY)           # faceLat(z_src) up into cos
box(64,15,34,10,"L = C · D  +  ‖δ‖  (L2)","적대항 D=cos(z_adv,z_src) 최소화  +  노이즈 페널티",RED,fc=tint(RED,0.1),tc=RED,fs=10.5,fsb=15)
arr(90.5,41.5,90.5,25,RED); ax.text(92.6,33,"D",fontproperties=FB,fontsize=12,color=RED)

# ---- feedback loop ----
curve(64,20,8,78,PUR,rad=-0.32,ls=(0,(5,3)),lw=2.4)
ax.text(33,25.6,"∂L/∂w 역전파 → Adam 으로 w 갱신  (수백 step 반복)",fontproperties=FB,fontsize=12.5,color=PUR,ha="center")

# ---- side notes ----
notes=[
 ("C", "공격강도 ↔ 노이즈크기 균형 (크게 주면 예산 다 씀)"),
 ("w 랜덤 초기화 크게", "cos=1 평탄면(gradient≈0) 탈출"),
 ("VAE fp32", "bf16는 gradient 너무 거칠어 D가 안 움직임"),
 ("EOT 평균", "jpeg/resize 후에도 살아남는 저주파 δ 학습"),
 ("목표(보호)", "D 최소화 → 출력 얼굴이 소스와 달라짐 (ISM_src ↓)"),
]
ax.add_patch(FancyBboxPatch((2,1.5),58,20,boxstyle="round,pad=0.5,rounding_size=1.2",lw=1.4,edgecolor=GREY,facecolor="#fbfbfc"))
ax.text(4,19.3,"설계 포인트",fontproperties=FB,fontsize=12,color=NAVY)
for i,(k,v) in enumerate(notes):
    y=16.6-i*3.0
    ax.text(4,y,"•  "+k+" :",fontproperties=FB,fontsize=10.5,color=INK,va="center")
    ax.text(23,y,v,fontproperties=F,fontsize=10.3,color="#333",va="center")

out="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/target_preserve/objective_diagram.png"
fig.savefig(out,dpi=120,bbox_inches="tight"); print("saved",out)
