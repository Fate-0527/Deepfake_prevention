# -*- coding: utf-8 -*-
"""Build the ArcFace inverse-warp latent mask and save it as .npy for the attacks.
Principle: fit the 5 landmarks to the standard arcface_dst template (same SimilarityTransform
insightface uses), define the face region IN THE TEMPLATE, then map it back with M^-1.
Rotation + scale are handled by the fit; no hand-picked expansion ratios.
Run (insightface env, has skimage): python target_preserve/make_arcface_mask.py"""
import os, numpy as np
from skimage import transform as trans
from matplotlib.path import Path

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
VW,VH=896,1184; LH,LW=VH//8,VW//8
kps=np.load(ROOT+"data/source_kps_vae.npy").astype(np.float32)

ARCFACE_DST=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                      [41.5493,92.3655],[70.7299,92.2041]],dtype=np.float32)
tform=trans.SimilarityTransform(); tform.estimate(kps,ARCFACE_DST)
M=tform.params; Minv=np.linalg.inv(M)

# face region defined in the 112x112 template (ellipse ~ forehead..chin, inset from corners)
EX,EY,RA,RB=56.0,60.0,52.0,60.0
t=np.linspace(0,2*np.pi,240)
tpl=np.stack([EX+RA*np.cos(t), EY+RB*np.sin(t)],1).astype(np.float32)
poly=(Minv @ np.concatenate([tpl,np.ones((len(tpl),1),np.float32)],1).T).T[:,:2]

gx,gy=np.meshgrid(np.arange(LW)*8+4, np.arange(LH)*8+4)      # latent cell centers in image px
lm=Path(poly).contains_points(np.stack([gx.ravel(),gy.ravel()],1)).reshape(LH,LW)

out=os.path.join(ROOT,"data","face_mask_arcface.npy"); np.save(out,lm)
np.save(os.path.join(ROOT,"data","face_poly_arcface.npy"),poly)
rot=np.degrees(np.arctan2(M[1,0],M[0,0])); sc=np.sqrt(M[0,0]**2+M[0,1]**2)
print(f"M: rotation {rot:+.2f} deg, scale {sc:.4f}")
print(f"mask cells: {int(lm.sum())}/{LH*LW}  ({lm.mean()*100:.2f}%)   grid {LH}x{LW}")
print("saved", out)
