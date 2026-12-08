# -*- coding: utf-8 -*-
"""STEPS sweep: run the true CW-L2 attack at a FIXED tau/kappa but several STEPS values,
to see whether the optimizer has actually converged (L2 should shrink then plateau as
STEPS grows -> confirms/denies the "minimal-norm" property CW is supposed to have).
Same core math as attack_tau_sweep.py, just looped over STEPS instead of TAU.

Run: CUDA_VISIBLE_DEVICES=0 SRC=00017,00069 TAU_FIXED=0.25 STEPS_LIST=50,100,150,200,300 \
     python celeba_study/attack_steps_sweep.py
"""
import os, time, json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage

DEV="cuda:0"; torch.cuda.set_device(0)
HERE=os.path.dirname(os.path.abspath(__file__))
SRCS=os.environ.get("SRC","00017").split(",")
STEPS_LIST=[int(x) for x in os.environ.get("STEPS_LIST","50,100,150,200,300").split(",")]
TAU=float(os.environ.get("TAU_FIXED","0.25"))
MASK=os.environ.get("MASK","arcface")
KAPPA=float(os.environ.get("KAPPA","0.05"))
BSEARCH=int(os.environ.get("BSEARCH","4"))
C_INIT=float(os.environ.get("C_INIT","3e4")); LR=float(os.environ.get("LR","0.01"))
ETA=float(os.environ.get("ETA",str(4/255)))
OUT_DIR=os.path.join(HERE,"protected_stepssweep"); os.makedirs(OUT_DIR,exist_ok=True)

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae",
                                           torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)

def lat(t): return vae.encode((t*2-1).unsqueeze(2)).latent_dist.mode()

def run_one(SRC, STEPS):
    tag=f"{SRC}_steps{STEPS:04d}"
    out_png=os.path.join(OUT_DIR,f"{tag}.png"); out_json=os.path.join(OUT_DIR,f"{tag}.json")
    if os.path.exists(out_png) and os.path.exists(out_json):
        print(f"skip {tag} (exists)", flush=True); return

    img=Image.open(os.path.join(HERE,"sources_ffhq",f"{SRC}.png")).convert("RGB")
    x01=torch.from_numpy(np.array(img).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
    z=np.load(os.path.join(HERE,"masks_ffhq",f"{SRC}.npz"))
    lm=torch.from_numpy(z[MASK]).to(DEV)
    with torch.no_grad(): z_src=lat(x01).detach()
    def face_lat(t): return t[:,:,0].permute(0,2,3,1)[:,lm]
    def s_of(t): return F.cosine_similarity(face_lat(t).flatten(1), face_lat(z_src).flatten(1)).mean()

    def init_w():
        x0=(x01+torch.empty_like(x01).uniform_(-ETA,ETA)).clamp(1e-6,1-1e-6)
        return torch.atanh(2*x0-1).clone().requires_grad_(True)

    best={"cost":float("inf"),"x":None,"s":None,"c":None}
    lo,hi,c=0.0,float("inf"),C_INIT; t0=time.time()
    for b in range(BSEARCH):
        w=init_w(); opt=torch.optim.Adam([w],lr=LR); s_min=9.0
        for i in range(STEPS):
            opt.zero_grad(set_to_none=True)
            xp=0.5*(torch.tanh(w)+1.0); d=xp-x01
            s=s_of(lat(xp)); fm=torch.clamp(s-TAU,min=-KAPPA)
            cost=(d*d).sum()
            (cost+c*fm).backward(); opt.step()
            with torch.no_grad():
                sv=s.item(); s_min=min(s_min,sv); cv=float(cost)
                if sv<=TAU and cv<best["cost"]: best.update(cost=cv,x=xp.detach().clone(),s=sv,c=c)
        ok=s_min<=TAU
        print(f"  [{tag}] round{b}: c={c:.4g} {'OK ' if ok else 'fail'} s_min={s_min:+.4f} ({time.time()-t0:.0f}s)", flush=True)
        if ok: hi=min(hi,c); c=(lo+hi)/2
        else:  lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10

    if best["x"] is None:
        print(f"NO SUCCESS  {tag}", flush=True)
        rec=dict(src=SRC,steps=STEPS,tau=TAU,mask=MASK,success=False,secs=round(time.time()-t0))
        json.dump(rec,open(out_json,"w"),indent=1); return

    d=best["x"]-x01
    Image.fromarray((best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()*255).round().astype("uint8")).save(out_png)
    rec=dict(src=SRC,steps=STEPS,tau=TAU,mask=MASK,success=True,c=best["c"],s=best["s"],
             L2=float(d.flatten().norm(p=2)),Linf=float(d.abs().max()*255),
             RMS=float((d**2).mean().sqrt()*255),secs=round(time.time()-t0))
    json.dump(rec,open(out_json,"w"),indent=1)
    print(f"[{tag}] DONE s={best['s']:.4f} L2={rec['L2']:.1f} Linf={rec['Linf']:.1f} ({rec['secs']}s)", flush=True)

for SRC in SRCS:
    for STEPS in STEPS_LIST:
        run_one(SRC, STEPS)
print("STEPS SWEEP DONE", flush=True)
