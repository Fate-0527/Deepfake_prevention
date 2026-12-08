import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""
CW TARGETED VAE attack: push the SOURCE's head VAE-latent toward the TARGET's latent, so the
swap reconstructs the TARGET face (output -> target original). This emulates, via noise, the
'no_VAE_src' ablation (VAE reads target -> face becomes target).

  z_target = VAE(target content resized to the HEAD's geometry)   # == ablation's vae_body
  D = 1 - cos(VAE(source+delta), z_target)
  f = clamp(D - margin, -kappa)      # minimize D -> source latent approaches target
  L = ||delta|| + C*f

Resolution-faithful (native pipeline VAE size, PNG save). VAE fp32.
Run: CUDA_VISIBLE_DEVICES=0 python attack/cw_vae_totarget.py
"""
import time
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV="cuda:0"; torch.cuda.set_device(0)
BASE="Qwen/Qwen-Image-Edit-2511"
EPS=float(_os.environ.get("EPS", str(16/255)))
STEPS=int(_os.environ.get("STEPS","250")); LR=float(_os.environ.get("LR","0.01"))
C=float(_os.environ.get("C","200.0")); MARGIN=0.0; KAPPA=0.05; RAND_INIT=1e-2
SRC=_os.environ.get("SRC","data/source.webp"); TGT=_os.environ.get("TGT","data/target.jpg")
OUT=_os.environ.get("OUT","data/protected_source_totarget.png")

print(f"=== CW VAE->TARGET | eps{EPS:.3f} steps{STEPS} C{C} ===")
pipe=QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
vae=pipe.vae.to(DEV).float().eval(); vae.requires_grad_(False)

head=Image.open(SRC).convert("RGB"); body=Image.open(TGT).convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, head.size[0]/head.size[1])
print(f"attack resolution: {vw}x{vh}")

# source at native head resolution, [0,1]
x01=(pipe.image_processor.preprocess(head, vh, vw).to(DEV, torch.float32)*0.5+0.5).clamp(0,1)
# target content resized to HEAD geometry (== ablation vae_body), the latent we aim for
tgt_sub=body.resize(head.size)
xt=(pipe.image_processor.preprocess(tgt_sub, vh, vw).to(DEV, torch.float32)*0.5+0.5).clamp(0,1)

def vae_lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
with torch.no_grad():
    z_target=vae_lat(xt).detach()
    d0=1-F.cosine_similarity(vae_lat(x01).float().flatten(1), z_target.float().flatten(1)).mean()
print(f"start D(source_latent, target_latent) = {d0.item():.4f}  (goal: -> 0)")

def cosd(a,b): return 1.0-F.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).mean()
w=(torch.randn_like(x01)*RAND_INIT).requires_grad_(True)
opt=torch.optim.Adam([w],lr=LR); best={"D":9,"x":None,"linf":0}
t0=time.time()
for step in range(STEPS):
    opt.zero_grad(set_to_none=True)
    delta=EPS*torch.tanh(w); x_adv=(x01+delta).clamp(0,1)
    D=cosd(vae_lat(x_adv), z_target)                 # want small (approach target)
    f=torch.clamp(D-MARGIN, min=-KAPPA)
    loss=delta.flatten().norm(p=2)+C*f
    loss.backward(); opt.step()
    with torch.no_grad():
        linf=(x_adv-x01).abs().max().item()
        if D.item()<best["D"]: best.update(D=D.item(),x=x_adv.detach().clone(),linf=linf)
    if step%25==0 or step==STEPS-1:
        print(f"[{step:03d}] D(->target)={D.item():.4f} Linf={linf*255:.1f}/255")
print(f"time={time.time()-t0:.0f}s BEST D={best['D']:.4f} Linf={best['linf']*255:.1f}/255")
xb=best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
Image.fromarray((xb*255).round().astype("uint8")).save(OUT)
print(f"saved {OUT} ({vw}x{vh}, PNG)")
