# -*- coding: utf-8 -*-
"""TRUE CW-L2 + SMOOTHNESS/CHROMA regularization to kill the visible mesh.
Diagnosis of the green mesh: (1) high-frequency checkerboard -> penalize total variation;
(2) saturated green/magenta -> penalize chroma (Cb/Cr) so noise stays in luminance.
Drop the failed inverse-variance perceptual weighting entirely.

    x'   = 0.5*(tanh(w)+1);  d = x'-x
    s    = cos(faceLat(E(x')), phi_src);  f = max(s-tau, -kappa)
    Lpix = ||d||_2^2  +  GAMMA*TV(d)  +  WC*||chroma(d)||_2^2
    min_w  Lpix + c*f      (binary search on c -> minimal PERCEPTUAL cost)

Run: CUDA_VISIBLE_DEVICES=0 MASK=arcface TAU=-0.3 GAMMA=0.03 WC=6 python target_preserve/attack_cw_smooth.py
"""
import os, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV="cuda:0"; torch.cuda.set_device(0)
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.dirname(os.path.abspath(__file__))
TAU=float(os.environ.get("TAU","-0.3")); KAPPA=float(os.environ.get("KAPPA","0.05"))
STEPS=int(os.environ.get("STEPS","200")); BSEARCH=int(os.environ.get("BSEARCH","5"))
C_INIT=float(os.environ.get("C_INIT","1e4")); LR=float(os.environ.get("LR","0.01"))
ETA=float(os.environ.get("ETA", str(4/255))); MASK=os.environ.get("MASK","arcface")
GAMMA=float(os.environ.get("GAMMA","0.03"))   # TV weight (smoothness)
WC=float(os.environ.get("WC","6.0"))          # chroma penalty (kills green/magenta)

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
def to01(pil): return torch.from_numpy(np.array(pil.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
x01=to01(src)
def lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
with torch.no_grad(): z_src=lat(x01).detach()
Lh,Lw=z_src.shape[-2],z_src.shape[-1]
if MASK=="arcface":
    lm=torch.from_numpy(np.load(ROOT+"data/face_mask_arcface_lm.npy")).to(DEV)
else:
    kps=np.load(ROOT+"data/source_kps_vae.npy"); x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
    bx0=max(0,x0-0.9*fw); bx1=min(vw,x1+0.9*fw); by0=max(0,y0-1.3*fh); by1=min(vh,y1+1.1*fh)
    lm=torch.zeros(Lh,Lw,dtype=torch.bool,device=DEV); lm[int(by0/8):int(by1/8)+1,int(bx0/8):int(bx1/8)+1]=True
def face_lat(z): return z[:,:,0].permute(0,2,3,1)[:,lm]
def s_of(z): return F.cosine_similarity(face_lat(z).flatten(1), face_lat(z_src).flatten(1)).mean()
print(f"MASK={MASK} cells={int(lm.sum())} | GAMMA(TV)={GAMMA} WC(chroma)={WC}", flush=True)

def chroma(d):   # RGB delta -> Cb,Cr delta (linear, no offset). penalize their energy.
    R,G,B=d[:,0],d[:,1],d[:,2]
    Cb=-0.168736*R-0.331264*G+0.5*B; Cr=0.5*R-0.418688*G-0.081312*B
    return (Cb*Cb+Cr*Cr).sum()
def tv(d):
    return (d[:,:,:,1:]-d[:,:,:,:-1]).abs().sum() + (d[:,:,1:,:]-d[:,:,:-1,:]).abs().sum()
def pix_cost(d):
    return (d*d).sum() + GAMMA*tv(d) + WC*chroma(d)

def init_w():
    x0=(x01+torch.empty_like(x01).uniform_(-ETA,ETA)).clamp(1e-6,1-1e-6)
    return torch.atanh(2*x0-1).clone().requires_grad_(True)

best={"cost":float("inf"),"x":None,"s":None,"c":None}
lo,hi,c=0.0,float("inf"),C_INIT; t_all=time.time()
for b in range(BSEARCH):
    w=init_w(); opt=torch.optim.Adam([w],lr=LR); ok=False; s_min=9.0; t0=time.time()
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        xp=0.5*(torch.tanh(w)+1.0); d=xp-x01
        s=s_of(lat(xp)); f=torch.clamp(s-TAU,min=-KAPPA)
        cost=pix_cost(d)
        (cost + c*f).backward(); opt.step()
        with torch.no_grad():
            sv=s.item(); s_min=min(s_min,sv); cv=cost.item()
            if sv<=TAU and cv<best["cost"]: best.update(cost=cv,x=xp.detach().clone(),s=sv,c=c)
        if i%50==0: print(f"  [c={c:.3g} {i:03d}] s={s.item():+.4f} L2={d.flatten().norm(p=2).item():.2f}", flush=True)
    print(f" round{b}: c={c:.4g} {'SUCCESS' if ok or (best['x'] is not None and best['c']==c) else 'fail'} s_min={s_min:+.4f} ({time.time()-t0:.0f}s)", flush=True)
    ok = s_min<=TAU
    if ok: hi=min(hi,c); c=(lo+hi)/2
    else:  lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10

print(f"\n=== CW+smooth (tau={TAU}) === total {time.time()-t_all:.0f}s")
if best["x"] is None: print("NO SUCCESS")
else:
    d=best["x"]-x01
    print(f"minimal d: L2={d.flatten().norm(p=2).item():.2f} Linf={d.abs().max().item()*255:.1f} RMS={(d**2).mean().sqrt().item()*255:.2f} s={best['s']:+.4f} c={best['c']:.4g}")
    xb=best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
    out=os.path.join(HERE,"protected",f"protect_cws_tau{TAU:+.2f}_{MASK}.png")
    Image.fromarray((xb*255).round().astype("uint8")).save(out); print("saved",out)
