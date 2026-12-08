# -*- coding: utf-8 -*-
"""TRUE CW-L2 + EOT(DiffJPEG/resize/blur/noise): minimal-norm delta that survives recompression.

    x'  = 0.5*(tanh(w)+1)                      (tanh = [0,1] image box; NO eps budget)
    d   = x' - x
    s_i = cos(faceLat(E(t_i(x'))), phi_src)    t_0 = identity, t_i>0 ~ T (jpeg/resize/blur/noise)
    f_i = max(s_i - tau, -kappa)               per-draw margin -> saturates independently
    min_w  ||d||_2^2 + c * mean_i f_i          L2 counted ONCE
    success: EOT-mean s_bar <= tau ; binary search over c -> minimal-norm robust delta

Run: CUDA_VISIBLE_DEVICES=0 TAU=-0.3 python target_preserve/attack_cw_eot.py
"""
import os, sys, time, random, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffjpeg import diff_jpeg
from diffusers import AutoencoderKLQwenImage
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV="cuda:0"; torch.cuda.set_device(0)
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.dirname(os.path.abspath(__file__))
TAU=float(os.environ.get("TAU","-0.3")); KAPPA=float(os.environ.get("KAPPA","0.05"))
STEPS=int(os.environ.get("STEPS","180")); BSEARCH=int(os.environ.get("BSEARCH","4"))
C_INIT=float(os.environ.get("C_INIT","1e4")); LR=float(os.environ.get("LR","0.01"))
ETA=float(os.environ.get("ETA", str(4/255))); K=int(os.environ.get("K","2"))

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1]); vw-=vw%8; vh-=vh%8
def to01(pil): return torch.from_numpy(np.array(pil.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
x01=to01(src)
def lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
with torch.no_grad(): z_src=lat(x01).detach()
Lh,Lw=z_src.shape[-2],z_src.shape[-1]
kps=np.load(ROOT+"data/source_kps_vae.npy")
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=max(0,x0-0.9*fw); bx1=min(vw,x1+0.9*fw); by0=max(0,y0-1.3*fh); by1=min(vh,y1+1.1*fh)
lm=torch.zeros(Lh,Lw,dtype=torch.bool,device=DEV)
lm[int(by0/8):int(by1/8)+1, int(bx0/8):int(bx1/8)+1]=True
def face_lat(z): return z[:,:,0].permute(0,2,3,1)[:,lm]
def s_of(z): return F.cosine_similarity(face_lat(z).flatten(1), face_lat(z_src).flatten(1)).mean()
print(f"latent face {int(lm.sum())}/{Lh*Lw} | TAU={TAU} KAPPA={KAPPA} K={K} (EOT draws) | CW-L2 + EOT", flush=True)

def gker(sig,k=5):
    ax=torch.arange(k,device=DEV).float()-(k-1)/2; g=torch.exp(-(ax**2)/(2*sig**2)); g/=g.sum()
    return (g[:,None]*g[None,:])[None,None].repeat(3,1,1,1)
def gblur(x,sig): return F.conv2d(F.pad(x,(2,)*4,mode="reflect"),gker(sig),groups=3)
def eot(x):
    y=x
    if random.random()<0.85: y=diff_jpeg(y, random.randint(35,85))
    if random.random()<0.5:
        s=random.uniform(0.5,1.0); nh,nw=(max(8,int(vh*s))//8)*8,(max(8,int(vw*s))//8)*8
        y=F.interpolate(y,size=(nh,nw),mode="bilinear",align_corners=False)
        y=F.interpolate(y,size=(vh,vw),mode="bilinear",align_corners=False)
    if random.random()<0.3: y=gblur(y,random.uniform(0.6,1.1))
    return (y+torch.empty_like(y).uniform_(-2/255,2/255)).clamp(0,1)

def init_w():
    x0=(x01+torch.empty_like(x01).uniform_(-ETA,ETA)).clamp(1e-6,1-1e-6)
    return torch.atanh(2*x0-1).clone().requires_grad_(True)

best={"l2":float("inf"),"x":None,"s":None,"c":None}
lo,hi,c=0.0,float("inf"),C_INIT; t_all=time.time()
for b in range(BSEARCH):
    w=init_w(); opt=torch.optim.Adam([w],lr=LR); ok=False; sbar_min=9.0; t0=time.time()
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True); sbar=0.0; l2v=0.0
        for j in range(K+1):                      # one VAE graph at a time (memory)
            xp=0.5*(torch.tanh(w)+1.0); d=xp-x01
            xt=xp if j==0 else eot(xp)
            s=s_of(lat(xt))
            f=torch.clamp(s-TAU, min=-KAPPA)      # per-draw margin, saturates independently
            term=(c/(K+1))*f
            if j==0: term=term+(d**2).sum()       # ||d||^2 counted ONCE
            term.backward()
            sbar+=s.item()/(K+1); l2v=d.flatten().norm(p=2).item()
        opt.step()
        with torch.no_grad():
            sbar_min=min(sbar_min,sbar)
            if sbar<=TAU:                          # robust success (EOT-mean)
                ok=True
                if l2v<best["l2"]: best.update(l2=l2v,x=(0.5*(torch.tanh(w)+1.0)).detach().clone(),s=sbar,c=c)
        if i%45==0: print(f"  [c={c:.3g} {i:03d}] s_bar={sbar:+.4f} L2={l2v:.2f}", flush=True)
    print(f" round{b}: c={c:.4g} {'SUCCESS' if ok else 'fail   '} s_bar_min={sbar_min:+.4f} ({time.time()-t0:.0f}s)", flush=True)
    if ok: hi=min(hi,c); c=(lo+hi)/2
    else:  lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10

print(f"\n=== CW+EOT (tau={TAU}) === total {time.time()-t_all:.0f}s")
if best["x"] is None: print("NO SUCCESS - raise C_INIT/STEPS or relax TAU")
else:
    d=best["x"]-x01
    print(f"minimal robust d: L2={d.flatten().norm(p=2).item():.2f}  Linf={d.abs().max().item()*255:.1f}/255  RMS={(d**2).mean().sqrt().item()*255:.2f}/255  s_bar={best['s']:+.4f}  (c={best['c']:.4g})")
    xb=best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
    out=os.path.join(HERE,"protected",f"protect_cweot_tau{TAU:+.2f}.png")
    Image.fromarray((xb*255).round().astype("uint8")).save(out); print("saved",out)
