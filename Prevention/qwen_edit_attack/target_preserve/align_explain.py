# -*- coding: utf-8 -*-
"""Explain 5-point least-squares alignment visually: my 5 pts vs template, and the transform that overlaps them."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from skimage import transform as trans

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
RED="#c1483a"; TEAL="#1f7a8c"; PUR="#6a4c93"; INK="#22303f"; MUTE="#8b95a1"; GRN="#2e8b57"
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
kps=np.load(ROOT+"data/source_kps_vae.npy").astype(np.float64)
dst=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
              [41.5493,92.3655],[70.7299,92.2041]])
names=["왼눈","오른눈","코","입왼","입오른"]
tf=trans.SimilarityTransform(); tf.estimate(kps,dst); M=tf.params
h=np.concatenate([kps,np.ones((5,1))],1); proj=(M@h.T).T[:,:2]

fig,axes=plt.subplots(1,3,figsize=(16.5,6.2)); fig.patch.set_facecolor("white")

def draw_pts(ax,P,c,lab,mk="o",s=170,txt=True):
    ax.scatter(P[:,0],P[:,1],s=s,c=c,marker=mk,zorder=4,edgecolors="white",linewidths=1.6,label=lab)
    if txt:
        for n,p in zip(names,P): ax.annotate(n,p,textcoords="offset points",xytext=(8,6),fontproperties=FB,fontsize=10,color=c)

# ---- panel 1: two separate point sets ----
ax=axes[0]
draw_pts(ax,kps,RED,"내 얼굴 5점 (원본)")
ax.set_title("① 두 점 세트\n내 얼굴 5점 (좌표만, 이미지 아님)",fontproperties=FB,fontsize=13,color=RED,pad=10)
ax.plot(kps[:,0].mean(),kps[:,1].mean(),"P",ms=15,c="black",zorder=5)
ax.annotate("무게중심",(kps[:,0].mean(),kps[:,1].mean()),xytext=(10,-18),textcoords="offset points",fontproperties=FB,fontsize=10)
ax.invert_yaxis(); ax.set_aspect("equal"); ax.grid(alpha=.25); ax.legend(prop=FB,loc="lower right")
ax.text(0.5,-0.14,"규격은 사진이 아니라 좌표 5개:\n눈(38,52)(74,52) 코(56,72) 입(42,92)(71,92)",
        transform=ax.transAxes,ha="center",fontproperties=F,fontsize=9.5,color=MUTE)

# ---- panel 2: overlay both, centered ----
ax=axes[1]
A=kps-kps.mean(0); B=dst-dst.mean(0)
draw_pts(ax,A*0.53,RED,"내 5점 (중심정렬·축소)",txt=False)
draw_pts(ax,B,TEAL,"규격 5점 (중심정렬)",mk="s",txt=False)
for a,b in zip(A*0.53,B): ax.plot([a[0],b[0]],[a[1],b[1]],color=MUTE,lw=1,ls=":",zorder=2)
ax.set_title("② 중심 맞추고 겹쳐보기\n아직 회전이 안 맞음 → 점선=어긋난 거리",fontproperties=FB,fontsize=13,color=INK,pad=10)
ax.invert_yaxis(); ax.set_aspect("equal"); ax.grid(alpha=.25); ax.legend(prop=FB,loc="lower right",fontsize=9)

# ---- panel 3: after full transform ----
ax=axes[2]
draw_pts(ax,proj,RED,"내 5점 (M 적용 후)",txt=False)
draw_pts(ax,dst,TEAL,"규격 5점",mk="s",txt=False)
for p,d in zip(proj,dst):
    ax.plot([p[0],d[0]],[p[1],d[1]],color=GRN,lw=1.4,zorder=2)
    ax.annotate(f"{np.linalg.norm(p-d):.1f}",( (p[0]+d[0])/2,(p[1]+d[1])/2),fontproperties=FB,fontsize=9,color=GRN)
ax.set_title("③ 회전+축소+이동(M) 적용\n거의 겹침 (평균오차 1.9px)",fontproperties=FB,fontsize=13,color=GRN,pad=10)
ax.invert_yaxis(); ax.set_aspect("equal"); ax.grid(alpha=.25); ax.legend(prop=FB,loc="lower right",fontsize=9)
ax.text(0.5,-0.14,f"M: 회전 {np.degrees(np.arctan2(M[1,0],M[0,0])):+.1f}°  ·  크기 {np.sqrt(M[0,0]**2+M[0,1]**2):.3f}",
        transform=ax.transAxes,ha="center",fontproperties=FB,fontsize=11,color=GRN)

fig.suptitle("5점 최소제곱 정렬 — 내 얼굴 점 5개를 표준 규격 위치에 겹치는 변환 M 찾기",fontproperties=FB,fontsize=16,color=INK,y=1.02)
fig.tight_layout()
out=ROOT+"target_preserve/align_explain.png"; fig.savefig(out,dpi=125,bbox_inches="tight",facecolor="white"); print("saved",out)
