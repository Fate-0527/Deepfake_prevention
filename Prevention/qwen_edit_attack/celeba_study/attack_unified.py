# -*- coding: utf-8 -*-
"""Unified CW protection attack over axis-B noise-shaping methods, on any prepared source.

Common CW core (all methods):
    x' = f(w);  d = x'-x;  s = cos(faceLat(E(x')), phi_src);  f_m = max(s-TAU, -KAPPA)
    min_w  PIXCOST(d)  +  c * f_m        with binary search on c  ->  minimal PIXCOST

METHOD selects PIXCOST (and the parametrisation for 'linf'):
    plain     : ||d||^2                                   (pure CW-L2 baseline)
    tvchroma  : ||d||^2 + GAMMA*TV(d) + WC*chroma(d)      (smooth + achromatic)
    linf      : ||d||^2   with  d = EPS*tanh(v)           (hard Linf cap; CW/PGD hybrid)
    lpips     : WL*LPIPS(x',x) + ||d||^2                  (optimise the perceptual metric itself)

Run: CUDA_VISIBLE_DEVICES=0 SRC=00028 METHOD=plain python celeba_study/attack_unified.py
"""
import os, time, json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage

DEV="cuda:0"; torch.cuda.set_device(0)
HERE=os.path.dirname(os.path.abspath(__file__))
SRC=os.environ.get("SRC","00028"); METHOD=os.environ.get("METHOD","plain")
MASK=os.environ.get("MASK","arcface")
TAU=float(os.environ.get("TAU","-0.3")); KAPPA=float(os.environ.get("KAPPA","0.05"))
STEPS=int(os.environ.get("STEPS","150")); BSEARCH=int(os.environ.get("BSEARCH","4"))
C_INIT=float(os.environ.get("C_INIT","1e4")); LR=float(os.environ.get("LR","0.01"))
ETA=float(os.environ.get("ETA",str(4/255)))
GAMMA=float(os.environ.get("GAMMA","0.03"))   # TV weight
WC=float(os.environ.get("WC","6.0"))          # chroma weight
EPS=float(os.environ.get("EPS",str(16/255)))  # linf cap
WL=float(os.environ.get("WL","3e4"))          # lpips weight (scaled to be comparable to ||d||^2)
os.makedirs(os.path.join(HERE,"protected"),exist_ok=True)

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae",
                                           torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
img=Image.open(os.path.join(HERE,"sources_ffhq",f"{SRC}.png")).convert("RGB")
x01=torch.from_numpy(np.array(img).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
z=np.load(os.path.join(HERE,"masks_ffhq",f"{SRC}.npz"))
lm=torch.from_numpy(z[MASK]).to(DEV)
def lat(t): return vae.encode((t*2-1).unsqueeze(2)).latent_dist.mode()
with torch.no_grad(): z_src=lat(x01).detach()
def face_lat(t): return t[:,:,0].permute(0,2,3,1)[:,lm]
def s_of(t): return F.cosine_similarity(face_lat(t).flatten(1), face_lat(z_src).flatten(1)).mean()
print(f"SRC={SRC} METHOD={METHOD} MASK={MASK} cells={int(lm.sum())} img={img.size}", flush=True)

_lp=None
if METHOD=="lpips":
    import lpips; _lp=lpips.LPIPS(net='alex').to(DEV)
    for p in _lp.parameters(): p.requires_grad_(False)

def tv(d): return (d[:,:,:,1:]-d[:,:,:,:-1]).abs().sum()+(d[:,:,1:,:]-d[:,:,:-1,:]).abs().sum()
def chroma(d):
    R,G,B=d[:,0],d[:,1],d[:,2]
    Cb=-0.168736*R-0.331264*G+0.5*B; Cr=0.5*R-0.418688*G-0.081312*B
    return (Cb*Cb+Cr*Cr).sum()
def pixcost(d,xp):
    base=(d*d).sum()
    if METHOD=="tvchroma": return base+GAMMA*tv(d)+WC*chroma(d)
    if METHOD=="lpips":    return WL*_lp(xp*2-1, x01*2-1).mean()+base
    return base                                    # plain, linf

def make_x(w):
    if METHOD=="linf":
        d=EPS*torch.tanh(w); return (x01+d).clamp(0,1)
    return 0.5*(torch.tanh(w)+1.0)

def init_w():
    if METHOD=="linf":
        return (torch.randn_like(x01)*0.8).requires_grad_(True)
    x0=(x01+torch.empty_like(x01).uniform_(-ETA,ETA)).clamp(1e-6,1-1e-6)
    return torch.atanh(2*x0-1).clone().requires_grad_(True)

best={"cost":float("inf"),"x":None,"s":None,"c":None}
lo,hi,c=0.0,float("inf"),C_INIT; t0=time.time()
for b in range(BSEARCH):
    w=init_w(); opt=torch.optim.Adam([w],lr=LR); s_min=9.0
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        xp=make_x(w); d=xp-x01
        s=s_of(lat(xp)); fm=torch.clamp(s-TAU,min=-KAPPA)
        cost=pixcost(d,xp)
        (cost+c*fm).backward(); opt.step()
        with torch.no_grad():
            sv=s.item(); s_min=min(s_min,sv); cv=float(cost)
            if sv<=TAU and cv<best["cost"]:
                best.update(cost=cv,x=xp.detach().clone(),s=sv,c=c)
    ok=s_min<=TAU
    print(f"  round{b}: c={c:.4g} {'OK ' if ok else 'fail'} s_min={s_min:+.4f} ({time.time()-t0:.0f}s)", flush=True)
    if ok: hi=min(hi,c); c=(lo+hi)/2
    else:  lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10

if best["x"] is None:
    print(f"NO SUCCESS  SRC={SRC} METHOD={METHOD}")
else:
    d=best["x"]-x01
    out=os.path.join(HERE,"protected",f"{SRC}_{METHOD}.png")
    Image.fromarray((best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()*255).round().astype("uint8")).save(out)
    rec=dict(src=SRC,method=METHOD,mask=MASK,tau=TAU,c=best["c"],s=best["s"],
             L2=float(d.flatten().norm(p=2)),Linf=float(d.abs().max()*255),
             RMS=float((d**2).mean().sqrt()*255),secs=round(time.time()-t0))
    print(json.dumps(rec)); print("saved",out)
    open(os.path.join(HERE,"protected",f"{SRC}_{METHOD}.json"),"w").write(json.dumps(rec,indent=1))
