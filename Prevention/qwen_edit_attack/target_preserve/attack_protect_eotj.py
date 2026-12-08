# -*- coding: utf-8 -*-
"""ROBUST protection via EOT that includes DIFFERENTIABLE JPEG (the failure mode of the
resize/blur-only EOT). Each step averages the push-away loss over clean + random draws of
{diff-jpeg(q~35..85), resize round-trip, blur, quant noise}. -> protect_eotj_eps{NNN}.png
Run: CUDA_VISIBLE_DEVICES=0 EPS_LIST=16,24 python target_preserve/attack_protect_eotj.py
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
EPS_LIST=[int(x) for x in os.environ.get("EPS_LIST","16,24").split(",")]
STEPS=int(os.environ.get("STEPS","220")); C=float(os.environ.get("C","200.0")); LR=0.01
RAND_INIT=float(os.environ.get("RAND_INIT","0.8")); K=int(os.environ.get("K","3"))

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
vw-=vw%8; vh-=vh%8   # jpeg needs /8 (896x1184 already ok)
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
print(f"latent face region {int(lm.sum())}/{Lh*Lw}  EOT+jpeg K={K}", flush=True)
WHOLE=os.environ.get("WHOLE","0")=="1"   # push the WHOLE head latent away (not just face box)
def face_lat(z): return z[:,:,0].permute(0,2,3,1)[:,lm]
def cos_src(z):
    if WHOLE: return F.cosine_similarity(z.flatten(1), z_src.flatten(1)).mean()
    return F.cosine_similarity(face_lat(z).flatten(1), face_lat(z_src).flatten(1)).mean()

def gker(sigma,k=5):
    ax=torch.arange(k,device=DEV).float()-(k-1)/2; g=torch.exp(-(ax**2)/(2*sigma**2)); g/=g.sum()
    return (g[:,None]*g[None,:])[None,None].repeat(3,1,1,1)
def gblur(x,sig): return F.conv2d(F.pad(x,(2,)*4,mode="reflect"),gker(sig),groups=3)

def eot(x):
    y=x
    if random.random()<0.85: y=diff_jpeg(y, random.randint(35,85))     # main failure mode
    if random.random()<0.5:                                            # resize round-trip
        s=random.uniform(0.5,1.0); nh,nw=(max(8,int(vh*s))//8)*8,(max(8,int(vw*s))//8)*8
        y=F.interpolate(y,size=(nh,nw),mode="bilinear",align_corners=False)
        y=F.interpolate(y,size=(vh,vw),mode="bilinear",align_corners=False)
    if random.random()<0.3: y=gblur(y,random.uniform(0.6,1.1))
    return (y+torch.empty_like(y).uniform_(-2/255,2/255)).clamp(0,1)

def run(eps_int):
    EPS=eps_int/255.
    w=(torch.randn_like(x01)*RAND_INIT).requires_grad_(True)
    opt=torch.optim.Adam([w],lr=LR); best={"cos":9,"x":None}; t0=time.time()
    for s in range(STEPS):
        opt.zero_grad(set_to_none=True); cbar=0.0
        for i in range(K+1):
            delta=EPS*torch.tanh(w); x_adv=(x01+delta).clamp(0,1)
            xt=x_adv if i==0 else eot(x_adv)
            c=cos_src(lat(xt)); lp=delta.flatten().norm(p=2)
            ((C*c+lp)/(K+1)).backward(); cbar+=c.item()/(K+1)
        opt.step()
        with torch.no_grad():
            xcur=(x01+EPS*torch.tanh(w)).clamp(0,1)
            if cbar<best["cos"]: best.update(cos=cbar,x=xcur.detach().clone())
        if s%40==0: print(f"  [{s:03d}] eotj-avg cos={cbar:.4f}", flush=True)
    xb=best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
    tag=f"protect_eotj{'w' if WHOLE else ''}_eps{eps_int:03d}"
    out=os.path.join(HERE,"protected",f"{tag}.png")
    Image.fromarray((xb*255).round().astype("uint8")).save(out)
    print(f"eps={eps_int:3d}/255  eotj cos 1.0->{best['cos']:.4f}  Linf={(best['x']-x01).abs().max().item()*255:.1f}  {time.time()-t0:.0f}s -> {os.path.basename(out)}", flush=True)

for e in EPS_LIST: run(e)
print("EOTJ DONE", flush=True)
