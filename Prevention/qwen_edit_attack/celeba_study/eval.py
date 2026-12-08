# -*- coding: utf-8 -*-
"""Unified evaluation for the CelebA-HQ study.

Two metric families, deliberately separated because they cost very differently:

  VISIBILITY (protected vs original)  -- NO SWAP NEEDED, instant
      LPIPS, SSIM, median|d| (face region), Linf, RMS, L2
  PROTECTION (swap output vs original source) -- needs a 5-min swap
      ISM_src, and ISM after JPEG/resize recompression

So axis-B (noise shaping) can be swept on visibility alone, and only the
finalists pay for swaps.

Usage:
  from eval import visibility, protection
  visibility(orig_png, protected_png, mask_npz)  -> dict
  protection(swap_png, orig_png)                 -> dict   (insightface env)
"""
import os, numpy as np
from PIL import Image

ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.join(ROOT,"celeba_study")

# ---------------- visibility (protect_image env: torch + lpips + skimage) ----------------
_lp=None
def _lpips_model():
    global _lp
    if _lp is None:
        import torch, lpips
        _lp=lpips.LPIPS(net='alex')
        if torch.cuda.is_available(): _lp=_lp.cuda()
    return _lp

def visibility(orig_path, prot_path, mask_npz=None, face_only=True):
    """LPIPS/SSIM over the whole image + pixel stats restricted to the face region."""
    import torch
    from skimage.metrics import structural_similarity as ssim
    a=np.asarray(Image.open(orig_path).convert("RGB"),dtype=np.float64)/255.
    b=np.asarray(Image.open(prot_path).convert("RGB"),dtype=np.float64)/255.
    assert a.shape==b.shape, f"shape mismatch {a.shape} vs {b.shape}"
    d=b-a; ad=np.abs(d)*255.

    # face-region pixel stats (where the noise actually lives)
    reg=ad.reshape(-1,3)
    if face_only and mask_npz is not None and os.path.exists(mask_npz):
        z=np.load(mask_npz, allow_pickle=True)
        lm=z["arcface"]                      # latent grid -> upsample to pixels
        H,W,_=a.shape
        px=np.asarray(Image.fromarray((lm*255).astype(np.uint8)).resize((W,H),Image.NEAREST))>127
        if px.any(): reg=ad[px]

    m=_lpips_model()
    dev="cuda" if torch.cuda.is_available() else "cpu"
    ta=torch.from_numpy(a).permute(2,0,1)[None].float().to(dev)*2-1
    tb=torch.from_numpy(b).permute(2,0,1)[None].float().to(dev)*2-1
    with torch.no_grad(): lp=float(m(ta,tb))

    return dict(
        LPIPS=lp,
        SSIM=float(ssim(a,b,channel_axis=2,data_range=1.0)),
        median=float(np.median(reg)), p90=float(np.percentile(reg,90)),
        Linf=float(ad.max()), RMS=float(np.sqrt(((d*255)**2).mean())),
        L2=float(np.sqrt((d**2).sum())),
    )

# ---------------- protection (insightface env) ----------------
_app=None
def _face_app():
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis
        IR="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
        _app=FaceAnalysis(name="antelopev2", root=IR, providers=["CUDAExecutionProvider","CPUExecutionProvider"])
        _app.prepare(ctx_id=0, det_size=(640,640)); _app.det_model.det_thresh=0.1
    return _app

def _emb(path):
    import cv2
    im=cv2.imread(path)
    if im is None: return None
    f=_face_app().get(im)
    if not f: return None
    g=sorted(f,key=lambda z:(z['bbox'][2]-z['bbox'][0])*(z['bbox'][3]-z['bbox'][1]))[-1]
    return g['embedding']

def protection(swap_path, orig_path):
    a=_emb(swap_path); b=_emb(orig_path)
    if a is None or b is None:
        return dict(ISM_src=None, detected=(a is not None))
    c=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    return dict(ISM_src=c, detected=True, protected=bool(c<0.30))

if __name__=="__main__":
    import sys, json
    if len(sys.argv)>=3:
        print(json.dumps(visibility(sys.argv[1],sys.argv[2], sys.argv[3] if len(sys.argv)>3 else None), indent=1))
    else:
        print(__doc__)
