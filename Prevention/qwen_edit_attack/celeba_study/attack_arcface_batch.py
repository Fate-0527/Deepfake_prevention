import os as _os
_os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""Baseline: PURE ArcFace identity-embedding attack (NullSwap/Anti-Forgery paradigm).
Maximizes 1-cos(ArcFace(x_adv), ArcFace(x)) under an L-inf eps budget, face-aligned.
NO VAE / NO Qwen loaded -> fast. Batch over CelebA-HQ sources, sharded.

  loss = -D_id ,  D_id = 1 - cos(ArcFace(x_adv), ArcFace(x)) ,  delta = eps*tanh(w)

This is the identity-space analogue of our VAE attack, to show on the SAME Qwen
face-swap that ID-embedding attacks keep PSNR/SSIM high but FAIL to protect (low CIDR).
Run: CUDA_VISIBLE_DEVICES=0 SHARD=0 NSHARDS=2 python celeba_study/attack_arcface_batch.py
"""
import sys, time, glob, json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.append("/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap")
from differentiable_arcface import DifferentiableArcFace

DEV="cuda:0"; torch.cuda.set_device(0)
ARC_ONNX="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap/models/antelopev2/glintr100.onnx"
HERE="celeba_study"
EPS   =float(_os.environ.get("EPS", str(16/255)))
STEPS =int(_os.environ.get("STEPS","200")); LR=float(_os.environ.get("LR","0.01"))
RAND_INIT=0.8
SHARD=int(_os.environ.get("SHARD","0")); NSHARDS=int(_os.environ.get("NSHARDS","1"))
SRC_DIR =_os.environ.get("SRC_DIR",  f"{HERE}/sources_celebahq")
MASK_DIR=_os.environ.get("MASK_DIR", f"{HERE}/masks_celebahq")
OUT_DIR =_os.environ.get("OUT_DIR",  f"{HERE}/protected_celebahq_arcface"); _os.makedirs(OUT_DIR,exist_ok=True)
LIMIT=int(_os.environ.get("LIMIT","0"))   # 0 = all

arc=DifferentiableArcFace(ARC_ONNX, DEV)
srcs=sorted(_os.path.splitext(_os.path.basename(p))[0] for p in glob.glob(f"{SRC_DIR}/*.png"))
srcs=[s for i,s in enumerate(srcs) if i%NSHARDS==SHARD]
if LIMIT: srcs=srcs[:LIMIT]
print(f"[arcface-attack] eps{EPS:.3f} steps{STEPS} shard {SHARD}/{NSHARDS} -> {len(srcs)} sources",flush=True)

def run_one(sid):
    out_png=f"{OUT_DIR}/{sid}_arcface.png"; out_json=f"{OUT_DIR}/{sid}_arcface.json"
    if _os.path.exists(out_png) and _os.path.exists(out_json): print(f"skip {sid}",flush=True); return
    img=Image.open(f"{SRC_DIR}/{sid}.png").convert("RGB"); W,H=img.size
    x01=torch.from_numpy(np.array(img,dtype="float32")/255.).permute(2,0,1)[None].to(DEV)
    kps=np.load(f"{MASK_DIR}/{sid}.npz")["kps"].astype("float32")
    theta=arc._theta(kps, W, H)
    with torch.no_grad(): e_clean=arc.embed(x01*255., kps, theta).detach()
    w=(torch.randn_like(x01)*RAND_INIT).requires_grad_(True); opt=torch.optim.Adam([w],lr=LR)
    best={"did":-1,"x":None,"linf":0}; t0=time.time()
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        x_adv=(x01+EPS*torch.tanh(w)).clamp(0,1)
        D_id=1.0-F.cosine_similarity(arc.embed(x_adv*255.,kps,theta).float().flatten(1), e_clean.float().flatten(1)).mean()
        (-D_id).backward(); opt.step()
        with torch.no_grad():
            if D_id.item()>best["did"]:
                best.update(did=D_id.item(), x=x_adv.detach().clone(), linf=(x_adv-x01).abs().max().item())
    d=best["x"]-x01
    Image.fromarray((best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()*255).round().astype("uint8")).save(out_png)
    rec=dict(src=sid,method="arcface",eps255=round(EPS*255,1),D_id=round(best["did"],4),
             L2=float(d.flatten().norm(p=2)),Linf=round(best["linf"]*255,1),
             RMS=float((d**2).mean().sqrt()*255),size=[W,H],secs=round(time.time()-t0))
    json.dump(rec,open(out_json,"w"),indent=1)
    print(f"[{sid}] D_id={best['did']:.3f} Linf={rec['Linf']:.1f}/255 L2={rec['L2']:.1f} ({rec['secs']}s)",flush=True)

for s in srcs: run_one(s)
print(f"ARCFACE ATTACK DONE shard {SHARD}",flush=True)
