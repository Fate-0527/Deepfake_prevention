# -*- coding: utf-8 -*-
"""PROTECTION attack (benign nullification): perturb the source so the headswap output
NO LONGER carries the victim's identity, while staying clean. UNTARGETED: push the head
FACE-region VAE latent AWAY from the source identity (minimize cosine to source).
delta over the whole image (default) or face-only (FACE_ONLY=1).
Run: CUDA_VISIBLE_DEVICES=0 EPS_LIST=12,16 python target_preserve/attack_protect.py
"""
import os, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV="cuda:0"; torch.cuda.set_device(0)
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.dirname(os.path.abspath(__file__))
EPS_LIST=[int(x) for x in os.environ.get("EPS_LIST","12,16").split(",")]
STEPS=int(os.environ.get("STEPS","300")); C=float(os.environ.get("C","200.0")); LR=0.01
RAND_INIT=float(os.environ.get("RAND_INIT","0.8"))   # large: escape cos=1 plateau (push-away)
FACE_ONLY=os.environ.get("FACE_ONLY","0")=="1"
os.makedirs(os.path.join(HERE,"protected"),exist_ok=True)

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
def to01(pil): return torch.from_numpy(np.array(pil.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
x01=to01(src)
def lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
with torch.no_grad(): z_src=lat(x01).detach()
Lh,Lw=z_src.shape[-2],z_src.shape[-1]

kps=np.load(ROOT+"data/source_kps_vae.npy")
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=max(0,x0-0.9*fw); bx1=min(vw,x1+0.9*fw); by0=max(0,y0-1.3*fh); by1=min(vh,y1+1.1*fh)
ys=torch.arange(vh,device=DEV).float()[:,None]; xs=torch.arange(vw,device=DEV).float()[None,:]
pix=((xs>=bx0)&(xs<=bx1)&(ys>=by0)&(ys<=by1)).float()
pix=F.avg_pool2d(pix[None,None],31,1,15)[0,0].clamp(0,1)
Mpix=pix[None,None].repeat(1,3,1,1) if FACE_ONLY else torch.ones(1,3,vh,vw,device=DEV)
lm=torch.zeros(Lh,Lw,dtype=torch.bool,device=DEV)
lm[int(by0/8):int(by1/8)+1, int(bx0/8):int(bx1/8)+1]=True
print(f"latent face region {int(lm.sum())}/{Lh*Lw}  delta={'face-only' if FACE_ONLY else 'whole-image'}", flush=True)

def face_lat(z): return z[:,:,0].permute(0,2,3,1)[:,lm]
def cos_src(z): return F.cosine_similarity(face_lat(z).flatten(1), face_lat(z_src).flatten(1)).mean()

def run(eps_int):
    EPS=eps_int/255.
    w=(torch.randn_like(x01)*RAND_INIT).requires_grad_(True)
    opt=torch.optim.Adam([w],lr=LR); best={"cos":9,"x":None,"linf":0}; t0=time.time()
    for s in range(STEPS):
        opt.zero_grad(set_to_none=True)
        delta=EPS*torch.tanh(w)*Mpix
        x_adv=(x01+delta).clamp(0,1)
        c=cos_src(lat(x_adv)); lp=delta.flatten().norm(p=2)
        (C*c+lp).backward(); opt.step()
        with torch.no_grad():
            linf=(x_adv-x01).abs().max().item()
            if c.item()<best["cos"]: best.update(cos=c.item(),x=x_adv.detach().clone(),linf=linf)
    xb=best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
    tag=f"protect_eps{eps_int:03d}"+("_faceonly" if FACE_ONLY else "")
    out=os.path.join(HERE,"protected",f"{tag}.png")
    Image.fromarray((xb*255).round().astype("uint8")).save(out)
    print(f"eps={eps_int:3d}/255  cos(face,src) 1.00->{best['cos']:.4f}  Linf={best['linf']*255:.1f}  {time.time()-t0:.0f}s  -> {tag}.png", flush=True)

for e in EPS_LIST: run(e)
print("PROTECT DONE", flush=True)
