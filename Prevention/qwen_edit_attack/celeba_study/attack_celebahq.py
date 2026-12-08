# -*- coding: utf-8 -*-
"""CelebA-HQ main-experiment CW-L2 attack (matches the FFHQ 89-image main settings).
Reads sources_celebahq/masks_celebahq. Single TAU. SHARD/NSHARDS for multi-GPU.
VAE_GROUP=qwen (default) or flux.

Run (2-GPU shard):
  CUDA_VISIBLE_DEVICES=0 SHARD=0 NSHARDS=2 VAE_GROUP=qwen python celeba_study/attack_celebahq.py
  CUDA_VISIBLE_DEVICES=1 SHARD=1 NSHARDS=2 VAE_GROUP=qwen python celeba_study/attack_celebahq.py
"""
import os, glob, time, json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage, AutoencoderKL

DEV="cuda:0"; torch.cuda.set_device(0)
HERE=os.path.dirname(os.path.abspath(__file__))
GROUP=os.environ.get("VAE_GROUP","qwen")
SHARD=int(os.environ.get("SHARD","0")); NSHARDS=int(os.environ.get("NSHARDS","1"))
MASK=os.environ.get("MASK","arcface")
TAU=float(os.environ.get("TAU","0.25")); KAPPA=float(os.environ.get("KAPPA","0.05"))
# qwen VAE converges in ~150 steps; flux VAE needs ~600 (5x slower)
STEPS=int(os.environ.get("STEPS", "150" if GROUP=="qwen" else "600"))
BSEARCH=int(os.environ.get("BSEARCH","4")); C_INIT=float(os.environ.get("C_INIT","3e4" if GROUP=="qwen" else "3e5"))
LR=float(os.environ.get("LR","0.01")); ETA=float(os.environ.get("ETA",str(4/255)))
SRC_DIR=os.environ.get("SRC_DIR",os.path.join(HERE,"sources_celebahq"))
MASK_DIR=os.environ.get("MASK_DIR",os.path.join(HERE,"masks_celebahq"))
OUT_DIR=os.environ.get("OUT_DIR",os.path.join(HERE,f"protected_celebahq_{GROUP}")); os.makedirs(OUT_DIR,exist_ok=True)

if GROUP=="qwen":
    vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511",subfolder="vae",torch_dtype=torch.float32).to(DEV).eval()
    enc=lambda t: vae.encode((t*2-1).unsqueeze(2)).latent_dist.mode()
else:
    vae=AutoencoderKL.from_pretrained("black-forest-labs/FLUX.1-Kontext-dev",subfolder="vae",torch_dtype=torch.float32).to(DEV).eval()
    enc=lambda t: vae.encode(t*2-1).latent_dist.mode()
vae.requires_grad_(False)
def grid(z): return z[:,:,0] if z.dim()==5 else z
print(f"[{GROUP}] VAE loaded, shard {SHARD}/{NSHARDS}, TAU={TAU} STEPS={STEPS} C_INIT={C_INIT:g}",flush=True)

srcs=sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SRC_DIR,"*.png")))
srcs=[s for i,s in enumerate(srcs) if i%NSHARDS==SHARD]
print(f"[{GROUP}] shard has {len(srcs)} sources",flush=True)

def run_one(SRC):
    tag=f"{SRC}_{GROUP}"
    out_png=os.path.join(OUT_DIR,f"{tag}.png"); out_json=os.path.join(OUT_DIR,f"{tag}.json")
    if os.path.exists(out_png) and os.path.exists(out_json): print(f"skip {tag}",flush=True); return
    img=Image.open(os.path.join(SRC_DIR,f"{SRC}.png")).convert("RGB")
    x01=torch.from_numpy(np.array(img).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
    lm=torch.from_numpy(np.load(os.path.join(MASK_DIR,f"{SRC}.npz"))[MASK]).to(DEV)
    with torch.no_grad(): z_src=enc(x01).detach()
    assert lm.shape==grid(z_src).shape[-2:], f"mask {tuple(lm.shape)} != {tuple(grid(z_src).shape[-2:])}"
    def face_lat(z): return grid(z).permute(0,2,3,1)[:,lm]
    phi=face_lat(z_src).flatten(1)
    def s_of(z): return F.cosine_similarity(face_lat(z).flatten(1),phi).mean()
    def init_w():
        x0=(x01+torch.empty_like(x01).uniform_(-ETA,ETA)).clamp(1e-6,1-1e-6)
        return torch.atanh(2*x0-1).clone().requires_grad_(True)
    best={"cost":float("inf"),"x":None,"s":None,"c":None}; lo,hi,c=0.0,float("inf"),C_INIT; t0=time.time()
    for b in range(BSEARCH):
        w=init_w(); opt=torch.optim.Adam([w],lr=LR); s_min=9.0
        for _ in range(STEPS):
            opt.zero_grad(set_to_none=True)
            xp=0.5*(torch.tanh(w)+1.0); d=xp-x01
            s=s_of(enc(xp)); fm=torch.clamp(s-TAU,min=-KAPPA); cost=(d*d).sum()
            (cost+c*fm).backward(); opt.step()
            with torch.no_grad():
                sv=s.item(); s_min=min(s_min,sv); cv=float(cost)
                if sv<=TAU and cv<best["cost"]: best.update(cost=cv,x=xp.detach().clone(),s=sv,c=c)
        ok=s_min<=TAU
        print(f"  [{tag}] r{b}: c={c:.4g} {'OK ' if ok else 'fail'} s_min={s_min:+.4f} ({time.time()-t0:.0f}s)",flush=True)
        if ok: hi=min(hi,c); c=(lo+hi)/2
        else:  lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10
    if best["x"] is None:
        json.dump(dict(src=SRC,vae_group=GROUP,tau=TAU,success=False,secs=round(time.time()-t0)),open(out_json,"w"),indent=1)
        print(f"NO SUCCESS {tag}",flush=True); return
    d=best["x"]-x01
    Image.fromarray((best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()*255).round().astype("uint8")).save(out_png)
    rec=dict(src=SRC,vae_group=GROUP,tau=TAU,kappa=KAPPA,steps=STEPS,mask=MASK,success=True,c=best["c"],s=best["s"],
             L2=float(d.flatten().norm(p=2)),Linf=float(d.abs().max()*255),RMS=float((d**2).mean().sqrt()*255),
             size=list(img.size),secs=round(time.time()-t0))
    json.dump(rec,open(out_json,"w"),indent=1)
    print(f"[{tag}] DONE s={best['s']:.4f} L2={rec['L2']:.1f} ({rec['secs']}s)",flush=True)

for S in srcs: run_one(S)
print(f"CELEBAHQ ATTACK DONE ({GROUP}) shard {SHARD}",flush=True)
