# -*- coding: utf-8 -*-
"""CW ensemble attack: VAE latent (whole-image, what Qwen reads) + ArcFace ID embedding
(direct on the ISM metric). Resolution-faithful (native pipeline VAE size, PNG save).

  D_vae = 1 - cos(VAE(x'), VAE(clean))       # whole-image reconstruction space
  D_id  = 1 - cos(ArcFace(x'), ArcFace(clean))# identity space (glintr100 == ISM model)
  L = ||delta|| + C*( lam_vae*max(M-D_vae,-k) + lam_id*max(M-D_id,-k) )   # maximize both

Run: CUDA_VISIBLE_DEVICES=0 python attack/cw_vae_arcface.py
"""
import os as _os, sys, time
_os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root

sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
sys.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap")
sys.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

try:
    from differentiable_arcface import DifferentiableArcFace
except:
    from attack.differentiable_arcface import DifferentiableArcFace

DEV = "cuda:0"; torch.cuda.set_device(0)
BASE = _os.environ.get("QWEN_MODEL", "Qwen/Qwen-Image-Edit-2511")
ARC_ONNX = _os.environ.get("ARC_ONNX", "/home/deepfake/Proactive_Defense/InstantID-faceswap/models/antelopev2/glintr100.onnx")
if not _os.path.exists(ARC_ONNX):
    ARC_ONNX = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap/models/antelopev2/glintr100.onnx"

EPS    = float(_os.environ.get("EPS", str(8/255)))
STEPS  = int(_os.environ.get("STEPS", "200"))
LR     = float(_os.environ.get("LR", "0.01"))
C      = float(_os.environ.get("C", "200.0"))
LAM_VAE= float(_os.environ.get("LAM_VAE", "1.0"))
LAM_ID = float(_os.environ.get("LAM_ID", "1.0"))
MARGIN = 1.0; KAPPA = 0.05; RAND_INIT = 0.8
SRC=_os.environ.get("SRC","data/source.webp")
KPS=_os.environ.get("KPS","data/source_kps_vae.npy")
OUT=_os.environ.get("OUT","data/protected_source_arc.png")

print(f"=== CW VAE+ArcFace 1:1 Ensemble | eps{EPS:.3f} steps{STEPS} C{C} lam_vae{LAM_VAE} lam_id{LAM_ID} ===", flush=True)
pipe=QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
vae=pipe.vae.to(DEV).float().eval(); vae.requires_grad_(False)
arc=DifferentiableArcFace(ARC_ONNX, DEV)          # glintr100 (== ISM model), float32

head=Image.open(SRC).convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, head.size[0]/head.size[1])
x01=(pipe.image_processor.preprocess(head, vh, vw).to(DEV, torch.float32)*0.5+0.5).clamp(0,1)  # (1,3,vh,vw)

kps=np.load(KPS) if _os.path.exists(KPS) else np.zeros((5,2))
theta=arc._theta(kps, vw, vh)                      # fixed alignment

def vae_lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
def arc_emb(x): return arc.embed(x*255.0, kps, theta)   # x in [0,1] -> 512-d

with torch.no_grad():
    z_clean=vae_lat(x01).detach()
    e_clean=arc_emb(x01).detach()

def cosd(a,b): return 1.0 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).mean()

w=(torch.randn_like(x01)*RAND_INIT).requires_grad_(True)
opt=torch.optim.Adam([w], lr=LR)
best={"score":-1,"x":None,"linf":0,"dvae":0,"did":0}
t0=time.time()
for step in range(STEPS):
    opt.zero_grad(set_to_none=True)
    delta=EPS*torch.tanh(w)
    x_adv=(x01+delta).clamp(0,1)
    D_vae=cosd(vae_lat(x_adv), z_clean)
    D_id =cosd(arc_emb(x_adv), e_clean)
    lp=delta.flatten().norm(p=2)
    f=LAM_VAE*torch.clamp(MARGIN-D_vae,min=-KAPPA)+LAM_ID*torch.clamp(MARGIN-D_id,min=-KAPPA)
    loss=lp + C*f
    loss.backward(); opt.step()
    with torch.no_grad():
        linf=(x_adv-x01).abs().max().item()
        score=LAM_VAE*D_vae.item()+LAM_ID*D_id.item()
        if score>best["score"]:
            best.update(score=score,x=x_adv.detach().clone(),linf=linf,dvae=D_vae.item(),did=D_id.item())
    if step%50==0 or step==STEPS-1:
        print(f"[{step:03d}] D_vae={D_vae.item():.4f} D_id={D_id.item():.4f} Linf={linf*255:.1f}/255", flush=True)

print(f"BEST D_vae={best['dvae']:.4f} D_id={best['did']:.4f} Linf={best['linf']*255:.1f}/255 in {time.time()-t0:.1f}s", flush=True)
xb=best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
_os.makedirs(_os.path.dirname(OUT), exist_ok=True)
Image.fromarray((xb*255).round().astype("uint8")).save(OUT)
print(f"Saved protected image to {OUT}", flush=True)
