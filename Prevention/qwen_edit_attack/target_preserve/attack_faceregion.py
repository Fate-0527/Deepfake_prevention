# -*- coding: utf-8 -*-
"""Face-region-localized TARGETED attack (Qwen VAE): push the head's FACE-region latent
toward the target's latent, so the swapped face becomes the TARGET (output preserves target).
delta is confined to the face pixels; loss matches only the face latent region.
Run: CUDA_VISIBLE_DEVICES=0 python target_preserve/attack_faceregion.py
"""
import os, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV="cuda:0"; torch.cuda.set_device(0)
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.dirname(os.path.abspath(__file__))
EPS=float(os.environ.get("EPS", str(16/255))); STEPS=int(os.environ.get("STEPS","250"))
C=float(os.environ.get("C","300.0")); LR=0.01; RAND_INIT=1e-2
OUT=os.path.join(HERE,"protected","protected_faceregion.png")

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)

src=Image.open(ROOT+"data/source.webp").convert("RGB")
tgt=Image.open(ROOT+"data/target.jpg").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])   # 896x1184
print(f"VAE res {vw}x{vh}")
def to01(pil): return torch.from_numpy(np.array(pil.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
x01=to01(src)
xt01=to01(tgt.resize(src.size))         # target content at source geometry (== no_VAE reference)
def lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()   # (1,16,1,H/8,W/8)
with torch.no_grad():
    z_tgt=lat(xt01).detach(); z_src=lat(x01).detach()
Lh,Lw=z_tgt.shape[-2],z_tgt.shape[-1]   # 148,112

# --- face masks from precomputed kps at (vw,vh) ---
kps=np.load(ROOT+"data/source_kps_vae.npy")   # 5x2 in 896x1184 frame
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=max(0,x0-0.9*fw); bx1=min(vw,x1+0.9*fw); by0=max(0,y0-1.3*fh); by1=min(vh,y1+1.1*fh)
print(f"face bbox px: ({bx0:.0f},{by0:.0f})-({bx1:.0f},{by1:.0f})")
# pixel mask (feathered) for delta
ys=torch.arange(vh,device=DEV).float()[:,None]; xs=torch.arange(vw,device=DEV).float()[None,:]
pix=((xs>=bx0)&(xs<=bx1)&(ys>=by0)&(ys<=by1)).float()
pix=F.avg_pool2d(pix[None,None],31,1,15)[0,0].clamp(0,1)   # feather edges
Mpix=pix[None,None].repeat(1,3,1,1)
# latent boolean mask for loss
lm=torch.zeros(Lh,Lw,dtype=torch.bool,device=DEV)
lm[int(by0/8):int(by1/8)+1, int(bx0/8):int(bx1/8)+1]=True
nface=int(lm.sum().item()); print(f"latent face region: {nface}/{Lh*Lw} positions")

def face_lat(z): return z[:,:,0].permute(0,2,3,1)[:,lm]   # (1, nface, 16)
def D_face(z): return 1 - F.cosine_similarity(face_lat(z).flatten(1), face_lat(z_tgt).flatten(1)).mean()

with torch.no_grad(): print(f"start D_face(src,tgt)={D_face(z_src).item():.4f} (목표: ->0, 얼굴 latent가 타겟에)")

w=(torch.randn_like(x01)*RAND_INIT).requires_grad_(True)
opt=torch.optim.Adam([w],lr=LR); best={"D":9,"x":None,"linf":0}
t0=time.time()
for s in range(STEPS):
    opt.zero_grad(set_to_none=True)
    delta=EPS*torch.tanh(w)*Mpix                 # delta confined to face pixels
    x_adv=(x01+delta).clamp(0,1)
    D=D_face(lat(x_adv))                          # push face latent -> target (minimize)
    lp=delta.flatten().norm(p=2)
    loss=C*D + lp
    loss.backward(); opt.step()
    with torch.no_grad():
        linf=(x_adv-x01).abs().max().item()
        if D.item()<best["D"]: best.update(D=D.item(),x=x_adv.detach().clone(),linf=linf)
    if s%25==0 or s==STEPS-1: print(f"[{s:03d}] D_face={D.item():.4f} Linf={linf*255:.1f}/255")
print(f"time={time.time()-t0:.0f}s BEST D_face={best['D']:.4f} Linf={best['linf']*255:.1f}/255")
xb=best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
Image.fromarray((xb*255).round().astype("uint8")).save(OUT)
print(f"saved {OUT} ({vw}x{vh}, PNG)")
