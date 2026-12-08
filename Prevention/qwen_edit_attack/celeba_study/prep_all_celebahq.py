# -*- coding: utf-8 -*-
"""Prep CelebA-HQ sources (single clean adult face) -> VAE-sized png + ArcFace inverse-warp
latent mask. Same pipeline as prep_all_ffhq.py, different source dir/outputs. CPU, resumable.
Run: N=100 python celeba_study/prep_all_celebahq.py
"""
import os, glob, math, json, numpy as np, cv2
from PIL import Image
from skimage import transform as trans
from matplotlib.path import Path
from insightface.app import FaceAnalysis

HERE=os.path.dirname(os.path.abspath(__file__))
SRCD="/data2/FaceDataset/CelebA_HQ/1024"
IR="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
VAE_IMAGE_SIZE=1048576; MIN_AGE=18
N=int(os.environ.get("N","100"))
ARCFACE_DST=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                      [41.5493,92.3655],[70.7299,92.2041]],dtype=np.float32)
for d in ("sources_celebahq","masks_celebahq"): os.makedirs(os.path.join(HERE,d),exist_ok=True)

app=FaceAnalysis(name="antelopev2",root=IR,providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1,det_size=(640,640)); app.det_model.det_thresh=0.05

def vae_dims(r):
    A=VAE_IMAGE_SIZE; return round(math.sqrt(A*r)/32)*32, round(math.sqrt(A/r)/32)*32

def arcface_mask(kps,vw,vh,Lh,Lw):
    tf=trans.SimilarityTransform(); tf.estimate(kps.astype(np.float32),ARCFACE_DST)
    Minv=np.linalg.inv(tf.params); t=np.linspace(0,2*np.pi,240)
    tpl=np.stack([56+52*np.cos(t),60+60*np.sin(t)],1).astype(np.float32)
    poly=(Minv@np.concatenate([tpl,np.ones((len(tpl),1),np.float32)],1).T).T[:,:2]
    gx,gy=np.meshgrid(np.arange(Lw)*8+4,np.arange(Lh)*8+4)
    m=Path(poly).contains_points(np.stack([gx.ravel(),gy.ravel()],1)).reshape(Lh,Lw)
    return m,poly,math.degrees(math.atan2(tf.params[1,0],tf.params[0,0]))

def bbox_mask(kps,vw,vh,Lh,Lw):
    x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
    bx0=max(0,x0-0.9*fw); bx1=min(vw,x1+0.9*fw); by0=max(0,y0-1.3*fh); by1=min(vh,y1+1.1*fh)
    m=np.zeros((Lh,Lw),bool); m[int(by0/8):int(by1/8)+1,int(bx0/8):int(bx1/8)+1]=True
    return m

files=sorted(glob.glob(os.path.join(SRCD,"*.jpeg"))+glob.glob(os.path.join(SRCD,"*.jpg"))
             +glob.glob(os.path.join(SRCD,"*.png")))
meta_path=os.path.join(HERE,"masks_celebahq","meta_all.json")
meta=json.load(open(meta_path)) if os.path.exists(meta_path) else {}
done=skip=0
for f in files:
    if done>=N: break
    sid=os.path.splitext(os.path.basename(f))[0]
    if sid in meta: done+=1; continue                      # resumable
    src=Image.open(f).convert("RGB")
    vw,vh=vae_dims(src.size[0]/src.size[1]); Lh,Lw=vh//8,vw//8
    im=src.resize((vw,vh))
    d=app.get(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
    if len(d)!=1: skip+=1; continue                        # need exactly one clean face
    g=d[0]
    if int(getattr(g,'age',0))<MIN_AGE: skip+=1; continue
    kps=g['kps'].astype(np.float32)
    mB,poly,rot=arcface_mask(kps,vw,vh,Lh,Lw); mA=bbox_mask(kps,vw,vh,Lh,Lw)
    im.save(os.path.join(HERE,"sources_celebahq",f"{sid}.png"))
    np.savez(os.path.join(HERE,"masks_celebahq",f"{sid}.npz"),
             kps=kps,arcface=mB,bbox=mA,poly=poly,vw=vw,vh=vh,rot=rot)
    meta[sid]=dict(vw=vw,vh=vh,cells_arcface=int(mB.sum()),cells_bbox=int(mA.sum()),
                   age=int(g.age),sex=str(g.sex),rot=float(rot))
    done+=1
    if done%25==0:
        json.dump(meta,open(meta_path,"w"),indent=1); print(f"  prepped {done} (skipped {skip})",flush=True)
json.dump(meta,open(meta_path,"w"),indent=1)
print(f"DONE prepped={done} skipped={skip} total_meta={len(meta)}")
