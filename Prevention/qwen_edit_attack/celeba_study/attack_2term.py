# -*- coding: utf-8 -*-
"""2-TERM ensemble CW-L2: L_vae (Qwen VAE face-region latent) + L_arc (glintr100 ALIGNED ArcFace, EOT).
netArc term REMOVED (its whole-image surrogate did not transfer to the proper aligned SimSwap pipeline).
One perturbation that protects BOTH VAE swappers (Qwen/Flux) AND ArcFace swappers (SimSwap/InstantID).
Keeps our VAE identity loss, ADDS ArcFace loss (FaceShield-style transferability).
Run: SRC_DIR=.. MASK_DIR=.. OUT_DIR=.. LIMIT=1 python attack_ensemble.py
"""
import os, sys, glob, json, time, random, numpy as np, torch, torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
from diffusers import AutoencoderKLQwenImage
sys.path.append("/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap")
from differentiable_arcface import DifferentiableArcFace
DEV="cuda:0"; torch.cuda.set_device(0)
ARC_ONNX="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap/models/antelopev2/glintr100.onnx"
TAU_VAE=float(os.environ.get("TAU_VAE","0.10")); TAU_ARC=float(os.environ.get("TAU_ARC","0.10")); KAPPA=0.05
LAM_VAE=float(os.environ.get("LAM_VAE","1.0")); LAM_ARC=float(os.environ.get("LAM_ARC","1.0"))
STEPS=int(os.environ.get("STEPS","300")); BSEARCH=int(os.environ.get("BSEARCH","3"))
C_INIT=float(os.environ.get("C_INIT","3e4")); LR=0.01; ETA=4/255
SRC_DIR=os.environ["SRC_DIR"]; MASK_DIR=os.environ["MASK_DIR"]; OUT_DIR=os.environ["OUT_DIR"]; os.makedirs(OUT_DIR,exist_ok=True)
LIMIT=int(os.environ.get("LIMIT","0"))
vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511",subfolder="vae",torch_dtype=torch.float32).to(DEV).eval(); vae.requires_grad_(False)
def venc(t): return vae.encode((t*2-1).unsqueeze(2)).latent_dist.mode()
def grid(z): return z[:,:,0] if z.dim()==5 else z
arc=DifferentiableArcFace(ARC_ONNX, DEV)
LAM_NET=float(os.environ.get("LAM_NET","0.0"))  # 2-term default: netArc OFF
import sys as _s; _s.path.insert(0,"/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap")
netArc=torch.load("/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap/arcface_model/arcface_checkpoint.tar",map_location=DEV,weights_only=False).eval()
for p in netArc.parameters(): p.requires_grad_(False)
def net_embed(xp,kps,theta): return netArc(F.interpolate(xp*2-1,size=(112,112),mode="nearest").contiguous()).flatten(1)  # match simswap_fake exactly: whole-image [-1,1] -> nearest 112
EOT_K=int(os.environ.get("EOT_K","4")); EOT_MIN=float(os.environ.get("EOT_MIN","0.25"))
def eot(xp):  # EOT robustness: random resize-roundtrip (low-pass at random scale) to survive swapper preprocessing
    if EOT_K<=0: return [xp]
    H,W=xp.shape[-2:]; outs=[xp]
    for _ in range(EOT_K-1):
        s=random.uniform(EOT_MIN,1.0); h2=max(32,int(H*s)); w2=max(32,int(W*s))
        outs.append(F.interpolate(F.interpolate(xp,size=(h2,w2),mode="bilinear",align_corners=False),size=(H,W),mode="bilinear",align_corners=False))
    return outs
print(f"[ensemble] TAU_vae={TAU_VAE} TAU_arc={TAU_ARC} LAM_vae={LAM_VAE} LAM_arc={LAM_ARC} LAM_net={LAM_NET} STEPS={STEPS}",flush=True)
srcs=sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"{SRC_DIR}/*.png"))
if LIMIT: srcs=srcs[:LIMIT]
SHARD=int(os.environ.get("SHARD","0")); NSHARD=int(os.environ.get("NSHARD","1"))
srcs=srcs[SHARD::NSHARD]
print(f"[shard {SHARD}/{NSHARD}] {len(srcs)} imgs", flush=True)
def run_one(sid):
    outp=f"{OUT_DIR}/{sid}.png"; outj=f"{OUT_DIR}/{sid}.json"
    if os.path.exists(outp) and os.path.exists(outj): print(f"skip {sid}",flush=True); return
    img=Image.open(f"{SRC_DIR}/{sid}.png").convert("RGB"); W,H=img.size
    x=torch.from_numpy(np.array(img,dtype="float32")/255.).permute(2,0,1)[None].to(DEV)
    npz=np.load(f"{MASK_DIR}/{sid}.npz"); lm=torch.from_numpy(npz["arcface"]).to(DEV); kps=npz["kps"].astype("float32")
    theta=arc._theta(kps,W,H)
    with torch.no_grad():
        z0=venc(x).detach(); phi=grid(z0).permute(0,2,3,1)[:,lm].flatten(1)
        e0=arc.embed(x*255.,kps,theta).detach()
        e0n=net_embed(x,kps,theta).detach()
    def s_vae(xp): return F.cosine_similarity(grid(venc(xp)).permute(0,2,3,1)[:,lm].flatten(1), phi).mean()
    def s_arc(xp): return sum(F.cosine_similarity(arc.embed(t*255.,kps,theta).float().flatten(1), e0.float().flatten(1)).mean() for t in eot(xp))/EOT_K
    def s_net(xp): return sum(F.cosine_similarity(net_embed(t,kps,theta).float(), e0n.float()).mean() for t in eot(xp))/EOT_K
    best={"cost":float("inf"),"x":None,"sv":None,"sa":None,"sn":None}; lo,hi,c=0.0,float("inf"),C_INIT; t0=time.time()
    for b in range(BSEARCH):
        x0=(x+torch.empty_like(x).uniform_(-ETA,ETA)).clamp(1e-6,1-1e-6); w=torch.atanh(2*x0-1).requires_grad_(True)
        opt=torch.optim.Adam([w],lr=LR); ok_any=False
        pbar=tqdm(range(STEPS), desc=f'{sid} r{b}', leave=False, mininterval=5.0, ncols=100)
        for _st in pbar:
            opt.zero_grad(set_to_none=True); xp=0.5*(torch.tanh(w)+1); d=xp-x
            _z=torch.zeros((),device=DEV)
            sv=s_vae(xp) if LAM_VAE>0 else _z; sa=s_arc(xp) if LAM_ARC>0 else _z; sn=s_net(xp) if LAM_NET>0 else _z; cost=(d*d).sum()
            margin=LAM_VAE*torch.clamp(sv-TAU_VAE,min=-KAPPA)+LAM_ARC*torch.clamp(sa-TAU_ARC,min=-KAPPA)+LAM_NET*torch.clamp(sn-TAU_ARC,min=-KAPPA)
            (cost+c*margin).backward(); opt.step()
            if _st%20==0: pbar.set_postfix(sv=f'{sv.item():.3f}', sa=f'{sa.item():.3f}', L2=f'{float(cost)**0.5:.1f}')
            with torch.no_grad():
                _ok=((sv.item()<=TAU_VAE) or LAM_VAE==0) and ((sa.item()<=TAU_ARC) or LAM_ARC==0) and ((sn.item()<=TAU_ARC) or LAM_NET==0)
                if _ok and float(cost)<best["cost"]:
                    best.update(cost=float(cost),x=xp.detach().clone(),sv=sv.item(),sa=sa.item(),sn=sn.item()); ok_any=True
        if ok_any: hi=min(hi,c); c=(lo+hi)/2
        else: lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10
        print(f"  r{b}: c={c:.3g} sv={sv.item():.3f} sa={sa.item():.3f} sn={sn.item():.3f} {'OK' if ok_any else 'fail'} ({time.time()-t0:.0f}s)",flush=True)
    xadv=best["x"] if best["x"] is not None else x; d=xadv-x
    Image.fromarray((xadv[0].permute(1,2,0).clamp(0,1).cpu().numpy()*255).round().astype("uint8")).save(outp)
    rec=dict(src=sid,tau_vae=TAU_VAE,tau_arc=TAU_ARC,s_vae=best["sv"],s_arc=best["sa"],s_net=best["sn"],
             L2=float(d.flatten().norm()),Linf=float(d.abs().max()*255),success=best["x"] is not None,secs=round(time.time()-t0))
    json.dump(rec,open(outj,"w"),indent=1); print(f"[{sid}] s_vae={best['sv']} s_arc={best['sa']} s_net={best['sn']} L2={rec['L2']:.1f} Linf={rec['Linf']:.0f} succ={rec['success']}",flush=True)
for s in tqdm(srcs, desc='images', ncols=100): run_one(s)
print("ENSEMBLE ATTACK DONE",flush=True)
