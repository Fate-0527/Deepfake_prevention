import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
# -*- coding: utf-8 -*-
"""Build the ArcFace inverse-warp face mask in OUTPUT-CANVAS coordinates: the swap output's
pixel dimensions match the SOURCE's aspect ratio (image=[body,head], image[-1]=head drives
calculate_dimensions), NOT the target's -- verified empirically (00196 source 1024x1024,
swap output 1024x1024, target.jpg 1500x2250). So the face-in-output mask must be built from
an ACTUAL swap output image, not from target.jpg directly.
Run (insightface env): python probe/make_output_mask.py
"""
import math, numpy as np, cv2
from PIL import Image
from skimage import transform as trans
from matplotlib.path import Path
from insightface.app import FaceAnalysis

IR = "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
ARCFACE_DST = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                        [41.5493,92.3655],[70.7299,92.2041]], dtype=np.float32)
REF = "celeba_study/swaps_clean/00196_clean.png"   # real swap output, any id works (fixed composition)

app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640,640)); app.det_model.det_thresh=0.05

im = Image.open(REF).convert("RGB")
vw, vh = im.size
d = app.get(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
assert len(d) >= 1, f"no face detected in {REF}"
g = sorted(d, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
kps = g['kps'].astype(np.float32)

Lh, Lw = vh//8, vw//8
tf = trans.SimilarityTransform(); tf.estimate(kps, ARCFACE_DST)
Minv = np.linalg.inv(tf.params); t = np.linspace(0, 2*np.pi, 240)
tpl = np.stack([56+52*np.cos(t), 60+60*np.sin(t)], 1).astype(np.float32)
poly = (Minv @ np.concatenate([tpl, np.ones((len(tpl),1),np.float32)],1).T).T[:,:2]
gx, gy = np.meshgrid(np.arange(Lw)*8+4, np.arange(Lh)*8+4)
mask = Path(poly).contains_points(np.stack([gx.ravel(), gy.ravel()],1)).reshape(Lh, Lw)

np.savez("data/output_mask_arcface.npz", mask=mask, kps=kps, vw=vw, vh=vh, poly=poly)
print(f"output canvas {vw}x{vh}  latent grid {Lw}x{Lh}  face cells={mask.sum()}")
print("saved -> data/output_mask_arcface.npz")
