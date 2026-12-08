# -*- coding: utf-8 -*-
"""True PGD-Linf protection attack (not CW): fixed epsilon budget, no margin, no binary
search -- always saturates the budget. Same core math as target_preserve/attack_protect.py,
ported to the celeba_study FFHQ sources/masks so it can be head-to-head compared against
attack_unified.py's CW (METHOD=plain) on the same identities.

    delta = EPS * tanh(w) * mask_pix        (epsilon-ball, not the CW [0,1] image box)
    min_w   C * cos(faceLat(E(x+delta)), phi_src)  +  ||delta||_2         (single pass)

Run: CUDA_VISIBLE_DEVICES=0 SRC=00028 MASK=arcface EPS_255=16 python celeba_study/attack_pgd.py
"""
import os, time, json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage

DEV="cuda:0"; torch.cuda.set_device(0)
HERE=os.path.dirname(os.path.abspath(__file__))
SRC=os.environ.get("SRC","00028"); MASK=os.environ.get("MASK","arcface")
EPS_255=float(os.environ.get("EPS_255","16")); EPS=EPS_255/255.
STEPS=int(os.environ.get("STEPS","300")); C=float(os.environ.get("C","200.0")); LR=0.01
RAND_INIT=float(os.environ.get("RAND_INIT","0.8"))
os.makedirs(os.path.join(HERE,"protected_pgd"),exist_ok=True)

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae",
                                           torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
img=Image.open(os.path.join(HERE,"sources_ffhq",f"{SRC}.png")).convert("RGB")
x01=torch.from_numpy(np.array(img).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
z=np.load(os.path.join(HERE,"masks_ffhq",f"{SRC}.npz"))
lm=torch.from_numpy(z[MASK]).to(DEV)          # latent-space face mask, same as CW
def lat(t): return vae.encode((t*2-1).unsqueeze(2)).latent_dist.mode()
with torch.no_grad(): z_src=lat(x01).detach()
def face_lat(t): return t[:,:,0].permute(0,2,3,1)[:,lm]
def s_of(t): return F.cosine_similarity(face_lat(t).flatten(1), face_lat(z_src).flatten(1)).mean()
print(f"SRC={SRC} METHOD=pgd EPS={EPS_255:.0f}/255 MASK={MASK} cells={int(lm.sum())} img={img.size}", flush=True)

w=(torch.randn_like(x01)*RAND_INIT).requires_grad_(True)
opt=torch.optim.Adam([w],lr=LR); best={"cos":9.0,"x":None}; t0=time.time()
for i in range(STEPS):
    opt.zero_grad(set_to_none=True)
    delta=EPS*torch.tanh(w)
    x_adv=(x01+delta).clamp(0,1)
    c=s_of(lat(x_adv)); l2=delta.flatten().norm(p=2)
    (C*c+l2).backward(); opt.step()
    with torch.no_grad():
        cv=c.item()
        if cv<best["cos"]: best.update(cos=cv,x=x_adv.detach().clone())

d=best["x"]-x01
out=os.path.join(HERE,"protected_pgd",f"{SRC}_pgd.png")
Image.fromarray((best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()*255).round().astype("uint8")).save(out)
rec=dict(src=SRC,method="pgd",mask=MASK,eps255=EPS_255,s=best["cos"],
         L2=float(d.flatten().norm(p=2)),Linf=float(d.abs().max()*255),
         RMS=float((d**2).mean().sqrt()*255),secs=round(time.time()-t0))
print(json.dumps(rec)); print("saved",out)
open(os.path.join(HERE,"protected_pgd",f"{SRC}_pgd.json"),"w").write(json.dumps(rec,indent=1))
