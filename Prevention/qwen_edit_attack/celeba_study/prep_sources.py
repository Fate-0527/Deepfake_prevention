# -*- coding: utf-8 -*-
"""Preprocess the 10 CelebA-HQ sources: resize to VAE grid, detect 5 landmarks,
and build ALL THREE face masks (A1 bbox-expansion / A2 ArcFace inverse-warp / A3 face parsing)
on the latent grid, so every attack can be run on any mask with identical data.

Run (insightface env): CUDA_VISIBLE_DEVICES=1 python celeba_study/prep_sources.py
"""
import os, math, json, numpy as np, cv2
from PIL import Image
from skimage import transform as trans
from matplotlib.path import Path
from insightface.app import FaceAnalysis

ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.join(ROOT,"celeba_study")
IMGD="/data2/FaceDataset/CelebA_HQ/1024"; ANNO="/data2/FaceDataset/CelebA_HQ/CelebAMask-HQ-mask-anno"
IR="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
VAE_IMAGE_SIZE=1048576
FACE_PARTS=["skin","nose","l_eye","r_eye","l_brow","r_brow","u_lip","l_lip","mouth"]
ARCFACE_DST=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                      [41.5493,92.3655],[70.7299,92.2041]],dtype=np.float32)

def vae_dims(ratio):
    A=VAE_IMAGE_SIZE
    return round(math.sqrt(A*ratio)/32)*32, round(math.sqrt(A/ratio)/32)*32

app=FaceAnalysis(name="antelopev2", root=IR, providers=["CUDAExecutionProvider","CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640,640))
# CelebA-HQ are extreme close-ups (face fills the frame) -> SCRFD confidence sits below the
# default 0.5. At 0.1 every source yields exactly one detection; 0.02 starts producing junk.
app.det_model.det_thresh=0.1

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
    rot=math.degrees(math.atan2(tf.params[1,0],tf.params[0,0]))
    return inside, poly, rot

def mask_parse(idx,vw,vh,Lh,Lw):
    m=np.zeros((512,512),bool)
    for part in FACE_PARTS:
        p=os.path.join(ANNO,str(idx//2000),f"{idx:05d}_{part}.png")
        if os.path.exists(p): m|=np.asarray(Image.open(p).convert("L"))>127
    big=np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((vw,vh),Image.NEAREST))>127
    blocks=big[:Lh*8,:Lw*8].reshape(Lh,8,Lw,8).mean(axis=(1,3))   # fraction of face pixels per cell
    return blocks>0.5

picks=np.load(ROOT+"data/celeba_picks.npy")
meta={}
print(f"{'idx':>8} {'VAE':>11} {'latent':>9} {'A1':>6} {'A2':>6} {'A3':>6} {'rot':>7}")
print("-"*60)
for idx in picks:
    idx=int(idx)
    src=Image.open(os.path.join(IMGD,f"img{idx:08d}.jpeg")).convert("RGB")
    vw,vh=vae_dims(src.size[0]/src.size[1]); Lh,Lw=vh//8,vw//8
    im=src.resize((vw,vh))
    sp=os.path.join(HERE,"sources",f"{idx:05d}.png"); im.save(sp)
    f=app.get(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
    if not f: print(f"{idx:8d}  NO FACE DETECTED - skipped"); continue
    g=sorted(f,key=lambda z:(z['bbox'][2]-z['bbox'][0])*(z['bbox'][3]-z['bbox'][1]))[-1]
    kps=g['kps'].astype(np.float32)
    mA=mask_bbox(kps,vw,vh,Lh,Lw)
    mB,poly,rot=mask_arcface(kps,vw,vh,Lh,Lw)
    mC=mask_parse(idx,vw,vh,Lh,Lw)
    np.savez(os.path.join(HERE,"masks",f"{idx:05d}.npz"),
             kps=kps, bbox=mA, arcface=mB, parse=mC, poly=poly, vw=vw, vh=vh, rot=rot)
    meta[str(idx)]=dict(vw=vw,vh=vh,Lh=Lh,Lw=Lw,cells=dict(bbox=int(mA.sum()),arcface=int(mB.sum()),parse=int(mC.sum())),rot=float(rot))
    print(f"{idx:8d} {vw}x{vh:<6} {Lh}x{Lw:<5} {int(mA.sum()):6d} {int(mB.sum()):6d} {int(mC.sum()):6d} {rot:+7.1f}")

json.dump(meta,open(os.path.join(HERE,"masks","meta.json"),"w"),indent=1)
print(f"\nprepared {len(meta)}/{len(picks)} sources -> celeba_study/{{sources,masks}}/")
