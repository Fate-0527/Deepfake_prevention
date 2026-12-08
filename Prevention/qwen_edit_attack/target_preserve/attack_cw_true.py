# -*- coding: utf-8 -*-
"""TRUE Carlini-Wagner L2 attack on the Qwen VAE identity latent  (NO epsilon budget).

    x'   = 0.5*(tanh(w)+1)            <- tanh used for the [0,1] IMAGE box (CW's original use)
    d    = x' - x                     <- perturbation is an OUTCOME, not constrained
    s(x')= cos(faceLat(E(x')), phi_src)
    f(x')= max(s(x') - tau, -kappa)   <- MARGIN: saturates at -kappa once s <= tau-kappa
    min_w  ||d||_2^2 + c * f(x')      <- once f saturates, only ||d||^2 remains -> d SHRINKS
    binary search over c  -> minimal-norm d that reaches s <= tau

Answers "what is the SMALLEST noise that pushes the VAE face latent to tau?"
Run: CUDA_VISIBLE_DEVICES=0 TAU=-0.1 python target_preserve/attack_cw_true.py
"""
import os, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV="cuda:0"; torch.cuda.set_device(0)
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.dirname(os.path.abspath(__file__))
TAU=float(os.environ.get("TAU","-0.1"))      # success threshold on latent cosine
KAPPA=float(os.environ.get("KAPPA","0.05"))  # confidence margin
STEPS=int(os.environ.get("STEPS","200"))     # Adam steps per c
BSEARCH=int(os.environ.get("BSEARCH","5"))   # binary-search rounds over c
C_INIT=float(os.environ.get("C_INIT","1e3"))
LR=float(os.environ.get("LR","0.01")); ETA=float(os.environ.get("ETA", str(4/255)))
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
MASK=os.environ.get("MASK","bbox")   # bbox=내 배율 사각형 / arcface=역워프 타원 / none=마스크 없음(전체 latent)
if MASK=="none":
    lm=torch.ones(Lh,Lw,dtype=torch.bool,device=DEV)   # 전체 latent 사용 = 마스크 없음
elif MASK=="arcface":
    lm=torch.from_numpy(np.load(ROOT+"data/face_mask_arcface_lm.npy")).to(DEV)
elif MASK in ("segformer","bisenet"):
    lm=torch.from_numpy(np.load(ROOT+f"data/face_mask_{MASK}_lm.npy")).to(DEV)
else:
    lm=torch.zeros(Lh,Lw,dtype=torch.bool,device=DEV)
    lm[int(by0/8):int(by1/8)+1, int(bx0/8):int(bx1/8)+1]=True
print(f"MASK={MASK}  얼굴칸 {int(lm.sum())}/{Lh*Lw}", flush=True)
def face_lat(z): return z[:,:,0].permute(0,2,3,1)[:,lm]
def s_of(z): return F.cosine_similarity(face_lat(z).flatten(1), face_lat(z_src).flatten(1)).mean()
N=x01.numel()
print(f"latent face region {int(lm.sum())}/{Lh*Lw} | TAU={TAU} KAPPA={KAPPA} | pixels N={N}", flush=True)

def init_w():
    """x0 = x + tiny uniform noise -> w0=atanh(2x0-1). Breaks the cos=1 plateau (grad exactly 0 at d=0)."""
    x0=(x01+torch.empty_like(x01).uniform_(-ETA,ETA)).clamp(1e-6,1-1e-6)
    return torch.atanh(2*x0-1).clone().requires_grad_(True)

best={"l2":float("inf"),"x":None,"s":None,"c":None}
lo, hi, c = 0.0, float("inf"), C_INIT
t_all=time.time()
for b in range(BSEARCH):
    w=init_w(); opt=torch.optim.Adam([w],lr=LR)
    ok=False; run_best_l2=float("inf"); s_min=9.0
    t0=time.time()
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        xp=0.5*(torch.tanh(w)+1.0)
        d=xp-x01
        s=s_of(lat(xp))
        f=torch.clamp(s-TAU, min=-KAPPA)          # margin: saturates -> grad 0 -> only ||d||^2 left
        l2sq=(d**2).sum()
        loss=l2sq + c*f
        loss.backward(); opt.step()
        with torch.no_grad():
            sv=s.item(); l2=d.flatten().norm(p=2).item(); s_min=min(s_min,sv)
            if sv<=TAU:                            # SUCCESS -> keep the smallest-norm one
                ok=True; run_best_l2=min(run_best_l2,l2)
                if l2<best["l2"]:
                    best.update(l2=l2,x=xp.detach().clone(),s=sv,c=c)
        if i%50==0:
            print(f"  [c={c:.3g} {i:03d}] s={s.item():+.4f} f={f.item():+.4f} L2={d.flatten().norm(p=2).item():.2f} Linf={d.abs().max().item()*255:.1f}", flush=True)
    print(f" round{b}: c={c:.4g} {'SUCCESS' if ok else 'fail   '} s_min={s_min:+.4f} bestL2_this={run_best_l2 if ok else float('nan'):.2f} ({time.time()-t0:.0f}s)", flush=True)
    if ok: hi=min(hi,c); c=(lo+hi)/2               # succeeded -> try SMALLER c (smaller noise)
    else:  lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10

print(f"\n=== TRUE CW result (tau={TAU}) ===  total {time.time()-t_all:.0f}s")
if best["x"] is None:
    print("NO SUCCESS - raise C_INIT / STEPS / relax TAU")
else:
    d=best["x"]-x01
    l2=d.flatten().norm(p=2).item(); linf=d.abs().max().item()*255; rms=(d**2).mean().sqrt().item()*255
    print(f"minimal-norm d:  L2={l2:.2f}   Linf={linf:.2f}/255   RMS={rms:.2f}/255   s={best['s']:+.4f}   (found at c={best['c']:.4g})")
    xb=best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
    mtag = "" if MASK=="bbox" else f"_{MASK}"
    out=os.path.join(HERE,"protected",f"protect_cw_tau{TAU:+.2f}{mtag}.png")
    Image.fromarray((xb*255).round().astype("uint8")).save(out)
    print("saved",out)
