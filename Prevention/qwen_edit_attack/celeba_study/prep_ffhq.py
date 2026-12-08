# -*- coding: utf-8 -*-
"""Preprocess the picked FFHQ sources: resize to the VAE grid, detect 5 landmarks,
build A1 (bbox-expansion) and A2 (ArcFace inverse-warp) latent masks.
A3 (face parsing) needs a parsing model for FFHQ and is handled separately.

Run (insightface env): CUDA_VISIBLE_DEVICES=1 python celeba_study/prep_ffhq.py
"""
import os, math, json, numpy as np, cv2
from PIL import Image
from skimage import transform as trans
from matplotlib.path import Path
from insightface.app import FaceAnalysis

ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.join(ROOT,"celeba_study")
IR="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
VAE_IMAGE_SIZE=1048576
ARCFACE_DST=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                      [41.5493,92.3655],[70.7299,92.2041]],dtype=np.float32)
for d in ("sources_ffhq","masks_ffhq"): os.makedirs(os.path.join(HERE,d),exist_ok=True)

def vae_dims(r):
    A=VAE_IMAGE_SIZE
    return round(math.sqrt(A*r)/32)*32, round(math.sqrt(A/r)/32)*32

app=FaceAnalysis(name="antelopev2", root=IR, providers=["CUDAExecutionProvider","CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640,640)); app.det_model.det_thresh=0.1

def mask_bbox(kps,vw,vh,Lh,Lw,ux=0.9,ut=1.3,ub=1.1):
    x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
    bx0=max(0,x0-ux*fw); bx1=min(vw,x1+ux*fw); by0=max(0,y0-ut*fh); by1=min(vh,y1+ub*fh)
    m=np.zeros((Lh,Lw),bool); m[int(by0/8):int(by1/8)+1,int(bx0/8):int(bx1/8)+1]=True
    return m

def mask_arcface(kps,vw,vh,Lh,Lw,ex=56.,ey=60.,ra=52.,rb=60.):
    tf=trans.SimilarityTransform(); tf.estimate(kps.astype(np.float32),ARCFACE_DST)
    Minv=np.linalg.inv(tf.params)
    t=np.linspace(0,2*np.pi,240)
    tpl=np.stack([ex+ra*np.cos(t), ey+rb*np.sin(t)],1).astype(np.float32)
    poly=(Minv@np.concatenate([tpl,np.ones((len(tpl),1),np.float32)],1).T).T[:,:2]
    gx,gy=np.meshgrid(np.arange(Lw)*8+4, np.arange(Lh)*8+4)
    inside=Path(poly).contains_points(np.stack([gx.ravel(),gy.ravel()],1)).reshape(Lh,Lw)
    return inside, poly, math.degrees(math.atan2(tf.params[1,0],tf.params[0,0]))

picks=json.load(open(os.path.join(HERE,"ffhq_picks.json")))
meta={}
print(f"{'id':>8} {'VAE':>11} {'latent':>9} {'A1':>7} {'A2':>7} {'A1/A2':>7} {'rot':>7}")
print("-"*62)
for r in picks:
    sid=os.path.splitext(os.path.basename(r["path"]))[0]
    src=Image.open(r["path"]).convert("RGB")
    vw,vh=vae_dims(src.size[0]/src.size[1]); Lh,Lw=vh//8,vw//8
    im=src.resize((vw,vh)); im.save(os.path.join(HERE,"sources_ffhq",f"{sid}.png"))
    f=app.get(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
    if not f: print(f"{sid:>8}  NO FACE"); continue
    g=sorted(f,key=lambda z:(z['bbox'][2]-z['bbox'][0])*(z['bbox'][3]-z['bbox'][1]))[-1]
    kps=g['kps'].astype(np.float32)
    mA=mask_bbox(kps,vw,vh,Lh,Lw); mB,poly,rot=mask_arcface(kps,vw,vh,Lh,Lw)
    np.savez(os.path.join(HERE,"masks_ffhq",f"{sid}.npz"),
             kps=kps,bbox=mA,arcface=mB,poly=poly,vw=vw,vh=vh,rot=rot)
    meta[sid]=dict(vw=vw,vh=vh,Lh=Lh,Lw=Lw,age=r["age"],sex=r["sex"],yaw=r["yaw"],
                   cells=dict(bbox=int(mA.sum()),arcface=int(mB.sum())),rot=float(rot))
    print(f"{sid:>8} {vw}x{vh:<6} {Lh}x{Lw:<5} {int(mA.sum()):7d} {int(mB.sum()):7d} {mA.sum()/max(mB.sum(),1):7.2f} {rot:+7.1f}")

json.dump(meta,open(os.path.join(HERE,"masks_ffhq","meta.json"),"w"),indent=1)
print(f"\nprepared {len(meta)}/{len(picks)} -> celeba_study/{{sources_ffhq,masks_ffhq}}/")
