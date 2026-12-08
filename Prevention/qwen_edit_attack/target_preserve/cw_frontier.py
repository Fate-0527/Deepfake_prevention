# -*- coding: utf-8 -*-
"""Matched-budget fair comparison: for each mask, run TRUE CW at several taus to trace the
noise-protection frontier point L2(tau). Loads the VAE ONCE and loops (mask,tau) combos.
Saves protect_cw_tau{T}_{mask}.png per combo and appends L2 to cw_frontier.csv.
Then we pick the tau whose L2 ~= bbox budget (30.9) and swap it to read ISM.
Run: CUDA_VISIBLE_DEVICES=0 python target_preserve/cw_frontier.py
"""
import os, time, csv, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV="cuda:0"; torch.cuda.set_device(0)
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.dirname(os.path.abspath(__file__))
KAPPA=0.05; STEPS=int(os.environ.get("STEPS","180")); BSEARCH=int(os.environ.get("BSEARCH","4"))
C_INIT=1e3; LR=0.01; ETA=4/255
os.makedirs(os.path.join(HERE,"protected"),exist_ok=True)
# (mask, tau) grid — chosen to bracket bbox's L2~=30.9 for the tighter masks
COMBOS=[("arcface",-0.50),("arcface",-0.70),
        ("bisenet",-0.65),("bisenet",-0.90)]

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
def to01(pil): return torch.from_numpy(np.array(pil.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
x01=to01(src)
def lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
with torch.no_grad(): z_src=lat(x01).detach()
Lh,Lw=z_src.shape[-2],z_src.shape[-1]

def load_mask(name):
    if name=="arcface": lm=np.load(ROOT+"data/face_mask_arcface_lm.npy")
    else: lm=np.load(ROOT+f"data/face_mask_{name}_lm.npy")
    return torch.from_numpy(lm).to(DEV)

def run(mask, TAU):
    lm=load_mask(mask)
    def face_lat(z): return z[:,:,0].permute(0,2,3,1)[:,lm]
    def s_of(z): return F.cosine_similarity(face_lat(z).flatten(1), face_lat(z_src).flatten(1)).mean()
    def init_w():
        x0=(x01+torch.empty_like(x01).uniform_(-ETA,ETA)).clamp(1e-6,1-1e-6)
        return torch.atanh(2*x0-1).clone().requires_grad_(True)
    best={"l2":float("inf"),"x":None,"s":None}; lo,hi,c=0.0,float("inf"),C_INIT
    for b in range(BSEARCH):
        w=init_w(); opt=torch.optim.Adam([w],lr=LR); ok=False; s_min=9.0
        for i in range(STEPS):
            opt.zero_grad(set_to_none=True)
            xp=0.5*(torch.tanh(w)+1.0); d=xp-x01; s=s_of(lat(xp))
            f=torch.clamp(s-TAU,min=-KAPPA); loss=(d**2).sum()+c*f
            loss.backward(); opt.step()
            with torch.no_grad():
                sv=s.item(); l2=d.flatten().norm(p=2).item(); s_min=min(s_min,sv)
                if sv<=TAU:
                    ok=True
                    if l2<best["l2"]: best.update(l2=l2,x=xp.detach().clone(),s=sv)
        if ok: hi=min(hi,c); c=(lo+hi)/2
        else:  lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10
    if best["x"] is None: return None
    xb=best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
    out=os.path.join(HERE,"protected",f"protect_cw_tau{TAU:+.2f}_{mask}.png")
    Image.fromarray((xb*255).round().astype("uint8")).save(out)
    return best["l2"], best["s"], out

rows=[]
for mask,tau in COMBOS:
    t0=time.time(); r=run(mask,tau)
    if r is None: print(f"{mask} tau={tau}: NO SUCCESS",flush=True); continue
    l2,s,out=r; rows.append((mask,tau,l2,s,os.path.basename(out)))
    print(f"{mask} tau={tau:+.2f}: L2={l2:.2f} s={s:+.4f} ({time.time()-t0:.0f}s) -> {os.path.basename(out)}",flush=True)
with open(os.path.join(HERE,"cw_frontier.csv"),"w",newline="") as fp:
    w=csv.writer(fp); w.writerow(["mask","tau","L2","s","file"]); w.writerows(rows)
print("\n=== frontier points ===")
for m,t,l,s,f in rows: print(f"  {m:9s} tau{t:+.2f}  L2={l:5.1f}")
print("target bbox budget L2~=30.9  -> pick nearest per mask, then swap.")
