# -*- coding: utf-8 -*-
"""Full pipeline for the presentation: 5 landmarks -> ArcFace-aligned mask -> CW noise on face latent."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
INK="#22303f"; RED="#c1483a"; TEAL="#1f7a8c"; PUR="#6a4c93"; AMB="#d98324"; GRN="#2e8b57"; MUTE="#8b95a1"; BG="#f7f8fa"

fig=plt.figure(figsize=(16.5,9.6)); fig.patch.set_facecolor("white")
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")
ax.text(50,97.5,"ArcFace 정렬 마스크 → CW 노이즈  전체 파이프라인",fontproperties=FB,fontsize=19,color=INK,ha="center")

def box(x,y,w,h,t,s,ec,fc="white",fs=9.5,fsb=12,tc=None,sc=None):
    tc=tc or ec
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.5,rounding_size=1.5",lw=2,edgecolor=ec,facecolor=fc))
    ax.text(x+w/2,y+h*(0.64 if s else 0.5),t,fontproperties=FB,fontsize=fsb,color=tc,ha="center",va="center")
    if s: ax.text(x+w/2,y+h*0.25,s,fontproperties=F,fontsize=fs,color=sc or MUTE,ha="center",va="center")
def ar(x1,y1,x2,y2,c=INK,lw=2.2,ls="-",rad=0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=16,lw=lw,color=c,linestyle=ls,shrinkA=3,shrinkB=3,connectionstyle=f"arc3,rad={rad}"))

# ===== PART 1: mask construction (offline, once) =====
ax.add_patch(FancyBboxPatch((1.5,58),97,32,boxstyle="round,pad=0.3,rounding_size=1",lw=1.3,edgecolor=MUTE,facecolor=BG,alpha=0.6))
ax.text(3.5,87.3,"1부 · 얼굴 마스크 만들기  (공격 전 1회, 미분 불필요)",fontproperties=FB,fontsize=12.5,color=INK)

box(2.5,64,15,15,"① 소스 이미지","보호할 내 사진",TEAL,fc="#e9f4f6",fsb=11)
box(21,64,15,15,"② 랜드마크 5점","SCRFD 검출\n눈·코·입",RED,fc="#fbecea",fs=8.5,fsb=11)
box(39.5,64,17,15,"③ 5점 최소제곱 정렬","M = Umeyama(SVD)\n회전 +3.2° · 크기 0.53",PUR,fc="#f3eefb",fs=8,fsb=10.5)
box(60,64,16,15,"④ 템플릿에 타원","112 규격 안\n중심(56,60) r(52,60)",PUR,fc="#f3eefb",fs=8,fsb=10.5)
box(79.5,64,18,15,"⑤ M inv 역워프 → 격자","원본으로 되돌림\n= latent 543칸 (lm)",GRN,fc="#eaf5ee",fs=8,fsb=10.5)
for a,b in [(17.5,21),(36,39.5),(56.5,60),(76,79.5)]: ar(a,71.5,b,71.5,MUTE)
ax.text(48,61,"핵심: 얼굴 위치 추측(임의 배율) 안 함 — ArcFace 표준이 '어디까지가 얼굴'인지 결정",
        fontproperties=F,fontsize=9.5,color=PUR,ha="center")

# arrow down to part 2
ar(88.5,64,88.5,53,GRN,lw=2.6)
ax.text(90,58,"lm\n(마스크)",fontproperties=FB,fontsize=9.5,color=GRN,ha="left",va="center")

# ===== PART 2: CW attack loop =====
ax.add_patch(FancyBboxPatch((1.5,4),97,47,boxstyle="round,pad=0.3,rounding_size=1",lw=1.3,edgecolor=MUTE,facecolor="#fbfaf7",alpha=0.7))
ax.text(3.5,47.6,"2부 · CW 노이즈 최적화  (수백 step 반복, 미분)",fontproperties=FB,fontsize=12.5,color=INK)

box(2.5,33,14,11,"w","자유 변수",PUR,fc="#f3eefb",fsb=12)
box(19,33,15,11,"δ = ½(tanh(w)+1) − x","이미지 전체, 예산제약 X",AMB,fc="#fdf3e6",fs=8,fsb=10.5)
box(37,33,15,11,"x′ = x + δ","노이즈 낀 소스",TEAL,fc="#e9f4f6",fsb=11)
box(55,33,15,11,"E(VAE 인코더)","고정 · fp32",TEAL,fc="#e9f4f6",fs=8.5,fsb=10.5)
box(73,33,24,11,"face_lat(z) = z[lm]","③⑤에서 만든 543칸만 슬라이싱",GRN,fc="#eaf5ee",fs=8.5,fsb=11)
for a,b in [(16.5,19),(34,37),(52,55),(70,73)]: ar(a,38.5,b,38.5,MUTE)
ar(85,53,85,44,GRN,lw=2.4)  # lm feeds into face_lat

# reference + cosine + loss
box(55,17,15,10,"face_lat(z_src)","원본 얼굴 latent\n(상수 기준)",MUTE,fc=BG,fs=8,fsb=10)
box(76,17,21,10,"s = cos(face_lat(x′), face_lat(src))","얼굴이 소스와 얼마나 닮았나",RED,fc="#fbecea",fs=8,fsb=10.5)
ar(85,33,86,27,TEAL); ar(70,22,76,22,MUTE)
box(24,7,44,10,"L = ‖δ‖²  +  c · max(s − τ, −κ)","노이즈 최소화  +  얼굴을 τ까지 밀어내기(margin)",RED,fc="#fbecea",fs=9,fsb=13.5)
ar(86,17,68,12,RED,rad=-0.15)

# feedback
ar(24,9,9,33,PUR,ls=(0,(5,3)),lw=2.2,rad=0.35)
ax.text(11,22,"∇w L → Adam\n(w 갱신)",fontproperties=FB,fontsize=9.5,color=PUR,ha="left",va="center")

# key takeaway strip
ax.text(50,1.7,"노이즈는 전체에 넣을 수 있지만, 손실이 '얼굴 543칸'만 보므로 → 얼굴 밖 δ는 이득 0 → L2가 스스로 0으로 깎음 → 노이즈가 얼굴에 집중",
        fontproperties=FB,fontsize=10,color=INK,ha="center")

out="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/target_preserve/pipeline_diagram.png"
fig.savefig(out,dpi=125,bbox_inches="tight",facecolor="white"); print("saved",out)
