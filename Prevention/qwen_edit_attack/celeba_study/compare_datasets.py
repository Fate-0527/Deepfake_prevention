# -*- coding: utf-8 -*-
"""Quantitative + visual comparison of FFHQ vs VGGFace2-HQ for our protection study.
Measures what actually matters to us: face fraction (drives axis-A mask discrimination),
resolution, sharpness, pose spread, detection reliability, and A1/A2 mask ratio.
Run (insightface env): CUDA_VISIBLE_DEVICES=1 python celeba_study/compare_datasets.py
"""
import os, glob, math, json, numpy as np, cv2
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from skimage import transform as trans
from matplotlib.path import Path as MPath
from insightface.app import FaceAnalysis

F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
IR="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
OUT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/results"
ARCFACE_DST=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                      [41.5493,92.3655],[70.7299,92.2041]],dtype=np.float32)
N=int(os.environ.get("N","60"))

app=FaceAnalysis(name="antelopev2",root=IR,providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1,det_size=(640,640)); app.det_model.det_thresh=0.1

def masks_ratio(kps,W,H):
    """A1 (bbox expansion) vs A2 (arcface inverse-warp) cell counts on a /8 latent grid."""
    Lh,Lw=H//8,W//8
    x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
    bx0=max(0,x0-0.9*fw); bx1=min(W,x1+0.9*fw); by0=max(0,y0-1.3*fh); by1=min(H,y1+1.1*fh)
    a1=(int(by1/8)+1-int(by0/8))*(int(bx1/8)+1-int(bx0/8))
    tf=trans.SimilarityTransform(); tf.estimate(kps.astype(np.float32),ARCFACE_DST)
    Minv=np.linalg.inv(tf.params); t=np.linspace(0,2*np.pi,180)
    tpl=np.stack([56+52*np.cos(t),60+60*np.sin(t)],1).astype(np.float32)
    poly=(Minv@np.concatenate([tpl,np.ones((len(tpl),1),np.float32)],1).T).T[:,:2]
    gx,gy=np.meshgrid(np.arange(Lw)*8+4,np.arange(Lh)*8+4)
    a2=MPath(poly).contains_points(np.stack([gx.ravel(),gy.ravel()],1)).sum()
    return a1,int(a2)

def survey(files,label):
    rows=[]; ndet0=0; nmulti=0
    for f in files:
        im=cv2.imread(f)
        if im is None:
            im=cv2.cvtColor(np.asarray(Image.open(f).convert("RGB")),cv2.COLOR_RGB2BGR)
        H,W=im.shape[:2]
        d=app.get(im)
        if len(d)==0: ndet0+=1; continue
        if len(d)>1: nmulti+=1
        g=sorted(d,key=lambda z:(z['bbox'][2]-z['bbox'][0])*(z['bbox'][3]-z['bbox'][1]))[-1]
        b=g['bbox']; frac=(b[2]-b[0])*(b[3]-b[1])/(W*H)
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        sharp=cv2.Laplacian(gray,cv2.CV_64F).var()
        le,re,nose=g['kps'][0],g['kps'][1],g['kps'][2]
        eyec=(le+re)/2; ipd=np.linalg.norm(re-le)+1e-6
        yaw=float((nose[0]-eyec[0])/ipd)
        a1,a2=masks_ratio(g['kps'],W,H)
        rows.append(dict(frac=frac,sharp=sharp,yaw=yaw,W=W,H=H,age=int(getattr(g,'age',0)),
                         sex=str(getattr(g,'sex','?')),a1=a1,a2=a2,ratio=a1/max(a2,1)))
    return dict(label=label,rows=rows,ndet0=ndet0,nmulti=nmulti,n=len(files))

ffhq=sorted(glob.glob("/data2/FaceDataset/FFHQ/images/*.webp"))[:N]
vgg =sorted(glob.glob("/data2/FaceDataset/VGGFace2-HQ/images/**/*.jpg",recursive=True))
vgg =vgg[::max(1,len(vgg)//N)][:N]
S=[survey(ffhq,"FFHQ 1024"),survey(vgg,"VGGFace2-HQ 512")]

print(f"{'metric':<26}{'FFHQ':>16}{'VGGFace2-HQ':>16}")
print("-"*58)
def line(name,fn,fmt="{:.1f}"):
    vals=[fn(s) for s in S]
    print(f"{name:<26}"+"".join(f"{fmt.format(v):>16}" for v in vals))
line("표본 수",           lambda s:len(s["rows"]),"{:.0f}")
line("검출 실패",         lambda s:s["ndet0"],"{:.0f}")
line("다인물 검출",       lambda s:s["nmulti"],"{:.0f}")
line("해상도(px)",        lambda s:np.median([r["W"] for r in s["rows"]]),"{:.0f}")
line("얼굴비중 중앙값(%)", lambda s:100*np.median([r["frac"] for r in s["rows"]]))
line("얼굴비중 5~95%(%)", lambda s:100*(np.percentile([r["frac"] for r in s["rows"]],95)-np.percentile([r["frac"] for r in s["rows"]],5)))
line("선명도(Laplacian)", lambda s:np.median([r["sharp"] for r in s["rows"]]),"{:.0f}")
line("yaw 표준편차",      lambda s:np.std([r["yaw"] for r in s["rows"]]),"{:.3f}")
line("연령 중앙값",       lambda s:np.median([r["age"] for r in s["rows"]]),"{:.0f}")
line("여성 비율(%)",      lambda s:100*np.mean([r["sex"]=="F" for r in s["rows"]]))
line("A1/A2 마스크비 ★",  lambda s:np.median([r["ratio"] for r in s["rows"]]),"{:.2f}")
print("\n★ A1/A2 가 1.0에 가까울수록 두 마스크가 같아져 축A(마스크) 비교 변별력이 사라짐")
print("   참고: Rihanna 상반신 = 1.69")

# ---- figure ----
fig=plt.figure(figsize=(15,8.6)); fig.patch.set_facecolor("white")
gs=fig.add_gridspec(3,4,height_ratios=[1.15,1.15,1.0],hspace=0.33,wspace=0.22)
for i,(S_,files) in enumerate(zip(S,[ffhq,vgg])):
    for j in range(4):
        ax=fig.add_subplot(gs[i,j]); im=Image.open(files[j*7]).convert("RGB")
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        if j==0: ax.set_ylabel(S_["label"],fontproperties=FB,fontsize=12)
COL=["#1f7a8c","#d98324"]
axa=fig.add_subplot(gs[2,0:2])
for s,c in zip(S,COL):
    axa.hist([100*r["frac"] for r in s["rows"]],bins=22,alpha=.6,label=s["label"],color=c)
axa.axvline(3,ls="--",color="#c1483a"); axa.text(3.5,axa.get_ylim()[1]*.8,"Rihanna ~3%",fontproperties=F,fontsize=9,color="#c1483a")
axa.set_xlabel("얼굴 비중 (%)",fontproperties=F,fontsize=11); axa.set_ylabel("빈도",fontproperties=F,fontsize=11)
axa.legend(prop=F,fontsize=9); axa.set_title("얼굴 비중 분포",fontproperties=FB,fontsize=12)
axb=fig.add_subplot(gs[2,2:4])
for s,c in zip(S,COL):
    axb.hist([r["ratio"] for r in s["rows"]],bins=22,alpha=.6,label=s["label"],color=c)
axb.axvline(1.69,ls="--",color="#c1483a"); axb.text(1.72,axb.get_ylim()[1]*.8,"Rihanna 1.69",fontproperties=F,fontsize=9,color="#c1483a")
axb.axvline(1.0,ls=":",color="#666"); axb.text(1.02,axb.get_ylim()[1]*.55,"1.0 = 변별력 없음",fontproperties=F,fontsize=9,color="#666")
axb.set_xlabel("A1/A2 마스크 크기비",fontproperties=F,fontsize=11); axb.set_ylabel("빈도",fontproperties=F,fontsize=11)
axb.legend(prop=F,fontsize=9); axb.set_title("축A 변별력 지표",fontproperties=FB,fontsize=12)
fig.suptitle("FFHQ vs VGGFace2-HQ — 보호 실험 적합성 비교",fontproperties=FB,fontsize=17,y=0.98)
o=os.path.join(OUT,"dataset_compare.png"); fig.savefig(o,dpi=115,bbox_inches="tight"); print("\nsaved",o)
