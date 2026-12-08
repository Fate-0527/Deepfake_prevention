# -*- coding: utf-8 -*-
"""핵심비교 A — SD1.5(512) 편집 방어: 우리 CW-VAE vs PhotoGuard vs PGD, 처음부터 구축.
공격 대상 = SD1.5 VAE 인코더 latent (편집기가 입력을 읽는 곳). protect_image env.

방법:
  ours  : 얼굴영역 CW-L2  min‖δ‖² + c·max(s−τ,−κ), s=cos(face_lat(x'),face_lat(x)), 이진탐색 c
  pg    : PhotoGuard encoder attack — VAE latent를 target(회색)으로, L∞ ε, PGD
  pgd   : PGD-Linf untargeted — ‖VAE(x')−VAE(x)‖ 최대화, L∞ ε

Run: CUDA_VISIBLE_DEVICES=0 METHOD=ours N=20 python attack_sd15.py
"""
import os, glob, json, time, math, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKL

DEV="cuda:0"; torch.cuda.set_device(0)
HERE=os.path.dirname(os.path.abspath(__file__))
CELEBA=os.path.join(HERE,"..","celeba_study")
SRCD=os.environ.get("SRC_DIR", os.path.join(CELEBA,"sources_celebahq"))
MASKD=os.environ.get("MASK_DIR", os.path.join(CELEBA,"masks_celebahq"))
METHOD=os.environ.get("METHOD","ours"); N=int(os.environ.get("N","20"))
TAU=float(os.environ.get("TAU","0.10")); KAPPA=0.05
STEPS=int(os.environ.get("STEPS","200")); BSEARCH=int(os.environ.get("BSEARCH","3"))
C_INIT=float(os.environ.get("C_INIT","1e4")); LR=0.01
EPS=float(os.environ.get("EPS", str(16/255)))
OUTD=os.path.join(HERE, {"ours":"protected_ours","ours_whole":"protected_ours_whole","pg":"protected_pg","pgd":"protected_pgd"}[METHOD] + os.environ.get("OUT_TAG",""))
os.makedirs(OUTD,exist_ok=True); os.makedirs(os.path.join(HERE,"sources"),exist_ok=True)

vae=AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5",subfolder="vae",torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
def enc(x): return vae.encode(x*2-1).latent_dist.mode()   # (1,4,64,64)
print(f"[SD1.5 attack] METHOD={METHOD} TAU={TAU} EPS={EPS*255:.0f}/255 STEPS={STEPS}",flush=True)

srcs=sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"{SRCD}/*.png"))[:N]

def mask64(sid):
    m=np.load(f"{MASKD}/{sid}.npz")["arcface"]                  # 128x128 bool (1024 latent)
    t=torch.from_numpy(m.astype("float32"))[None,None]
    return (F.interpolate(t,size=(64,64),mode="nearest")[0,0]>0.5).to(DEV)   # 64x64 bool

def run_one(sid):
    outp=f"{OUTD}/{sid}.png"; outj=f"{OUTD}/{sid}.json"
    if os.path.exists(outp) and os.path.exists(outj): print(f"skip {sid}",flush=True); return
    img=Image.open(f"{SRCD}/{sid}.png").convert("RGB").resize((512,512),Image.LANCZOS)
    img.save(f"{HERE}/sources/{sid}.png")
    x=torch.from_numpy(np.array(img,dtype="float32")/255.).permute(2,0,1)[None].to(DEV)
    with torch.no_grad(): z0=enc(x).detach()
    t0=time.time()
    if METHOD in ("ours","ours_whole"):
        if METHOD=="ours":
            lm=mask64(sid)
            def feat(z): return z.permute(0,2,3,1)[:,lm].flatten(1)   # 얼굴영역만
        else:
            def feat(z): return z.flatten(1)                          # 전체 latent
        phi=feat(z0)
        def s_of(z): return F.cosine_similarity(feat(z),phi).mean()
        best={"cost":float("inf"),"x":None,"s":None}; lo,hi,c=0.0,float("inf"),C_INIT
        for b in range(BSEARCH):
            x0=(x+torch.empty_like(x).uniform_(-EPS,EPS)).clamp(1e-6,1-1e-6)
            w=torch.atanh(2*x0-1).requires_grad_(True); opt=torch.optim.Adam([w],lr=LR); smin=9
            for _ in range(STEPS):
                opt.zero_grad(set_to_none=True); xp=0.5*(torch.tanh(w)+1); d=xp-x
                s=s_of(enc(xp)); cost=(d*d).sum(); (cost+c*torch.clamp(s-TAU,min=-KAPPA)).backward(); opt.step()
                with torch.no_grad():
                    sv=s.item(); smin=min(smin,sv)
                    if sv<=TAU and float(cost)<best["cost"]: best.update(cost=float(cost),x=xp.detach().clone(),s=sv)
            ok=smin<=TAU
            if ok: hi=min(hi,c); c=(lo+hi)/2
            else: lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10
        xadv=best["x"] if best["x"] is not None else x
        info=dict(s=best["s"],success=best["x"] is not None)
    else:
        # L-inf PGD; pg=targeted to gray latent, pgd=untargeted maximize latent shift
        if METHOD=="pg":
            with torch.no_grad(): ztgt=enc(torch.full_like(x,0.5)).detach()
        w=torch.zeros_like(x,requires_grad=True); opt=torch.optim.Adam([w],lr=LR)
        for _ in range(STEPS):
            opt.zero_grad(set_to_none=True); xadv=(x+EPS*torch.tanh(w)).clamp(0,1)
            z=enc(xadv)
            loss=((z-ztgt)**2).mean() if METHOD=="pg" else -((z-z0)**2).mean()
            loss.backward(); opt.step()
        xadv=(x+EPS*torch.tanh(w)).clamp(0,1).detach(); info=dict()
    d=xadv-x
    Image.fromarray((xadv[0].permute(1,2,0).clamp(0,1).cpu().numpy()*255).round().astype("uint8")).save(outp)
    rec=dict(src=sid,method=METHOD,tau=TAU,L2=float(d.flatten().norm()),Linf=float(d.abs().max()*255),
             secs=round(time.time()-t0),**info)
    json.dump(rec,open(outj,"w"),indent=1); print(f"[{sid}] {METHOD} L2={rec['L2']:.1f} Linf={rec['Linf']:.0f} ({rec['secs']}s) {info}",flush=True)

for s in srcs: run_one(s)
print(f"SD15 ATTACK DONE ({METHOD})",flush=True)
