# -*- coding: utf-8 -*-
"""[.33 로컬 판본] Blackwell attack_ensemble_enc.py(272e5c67) 에서 경로 2곳만 .33 에 맞춘 사본.
손실/병합 로직은 손대지 않았다. 이름을 달리한 이유: 같은 파일명이 머신마다 다르면 산출물이 섞인다.

Ensemble CW-L2 attack: L_vae (Qwen VAE face-region cosine) + L_arc (ArcFace cosine).
One perturbation that protects BOTH VAE swappers (Qwen/Flux) AND ArcFace swappers (SimSwap/InstantID).
Keeps our VAE identity loss, ADDS ArcFace loss (FaceShield-style transferability).
Run: SRC_DIR=.. MASK_DIR=.. OUT_DIR=.. LIMIT=1 python attack_ensemble.py
"""
import os, sys, glob, json, time, random, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage
sys.path.append("/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap")   # .33 경로
from differentiable_arcface import DifferentiableArcFace
DEV="cuda:0"; torch.cuda.set_device(0)
ARC_ONNX=os.environ.get("ARC_ONNX","/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap/models/antelopev2/glintr100.onnx")   # .33 경로 + env 오버라이드
TAU_VAE=float(os.environ.get("TAU_VAE","0.10")); TAU_ARC=float(os.environ.get("TAU_ARC","-0.50")); KAPPA=0.05
LAM_VAE=float(os.environ.get("LAM_VAE","1.0")); LAM_ARC=float(os.environ.get("LAM_ARC","1.0"))  # 확정 비율 1:1 (λ스윕 N=17, 2026-08-17)
STEPS=int(os.environ.get("STEPS","300")); BSEARCH=int(os.environ.get("BSEARCH","3"))
C_INIT=float(os.environ.get("C_INIT","3e4")); LR=0.01; ETA=4/255
SRC_DIR=os.environ["SRC_DIR"]; MASK_DIR=os.environ["MASK_DIR"]; OUT_DIR=os.environ["OUT_DIR"]; os.makedirs(OUT_DIR,exist_ok=True)
LIMIT=int(os.environ.get("LIMIT","0"))
vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511",subfolder="vae",torch_dtype=torch.float32).to(DEV).eval(); vae.requires_grad_(False)
def venc(t): return vae.encode((t*2-1).unsqueeze(2)).latent_dist.mode()
def grid(z): return z[:,:,0] if z.dim()==5 else z
arc=DifferentiableArcFace(ARC_ONNX, DEV)
LAM_NET=float(os.environ.get("LAM_NET","1.0"))
import sys as _s; _s.path.insert(0,"/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap")
netArc=torch.load("/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap/arcface_model/arcface_checkpoint.tar",map_location=DEV,weights_only=False).eval()
for p in netArc.parameters(): p.requires_grad_(False)
def net_embed(xp,kps,theta): return netArc(F.interpolate(xp*2-1,size=(112,112),mode="nearest").contiguous()).flatten(1)  # match simswap_fake exactly: whole-image [-1,1] -> nearest 112
ID_MODE = os.environ.get("ID_MODE", "max3")   # glint | max(IRSE,glint)
LAM_IRSE = float(os.environ.get("LAM_IRSE", "0"))
irse = None
if ID_MODE in ("max","max3","max4") or "irse" in ID_MODE or LAM_IRSE > 0:
    import sys as _s2; _s2.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap")
    irse = torch.load(os.environ["IRSE_CKPT"], map_location=DEV, weights_only=False).eval()
    for _p in irse.parameters(): _p.requires_grad_(False)
    _IMN_M = torch.tensor([0.485,0.456,0.406], device=DEV).view(1,3,1,1)
    _IMN_S = torch.tensor([0.229,0.224,0.225], device=DEV).view(1,3,1,1)
    def irse_embed(xp):   # FaceShield 전처리 복제: ImageNet 정규화 -> nearest 112
        return irse(F.interpolate((xp - _IMN_M) / _IMN_S, size=(112,112), mode="nearest").contiguous()).flatten(1)
    print("[irse] loaded", os.environ["IRSE_CKPT"], flush=True)

fnet = None
if ID_MODE in ("max3","max4"):
    from facenet_pytorch import InceptionResnetV1
    fnet = InceptionResnetV1(pretrained="vggface2").eval().to(DEV)
    for _p in fnet.parameters(): _p.requires_grad_(False)
    def fnet_embed(xp):   # facenet-pytorch 표준 전처리: 160x160, (x*255-127.5)/128
        z = F.interpolate(xp, size=(160,160), mode="bilinear", align_corners=False)
        return fnet((z*255.0 - 127.5) / 128.0).flatten(1)
    print("[facenet] loaded vggface2 (InceptionResnetV1)", flush=True)

r50 = None
if ID_MODE == "max4" or "r50" in ID_MODE:
    r50 = DifferentiableArcFace(os.environ.get("R50_ONNX","/tmp/arcface_w600k_r50.onnx"), DEV)
    print("[r50] loaded arcface_w600k_r50 (IR-50 / WebFace600K)", flush=True)

g360 = None
if "g360" in ID_MODE:
    import sys as _sg; _sg.path.insert(0, "/tmp/glint")
    from backbones import get_model as _gm
    g360 = _gm("r100", dropout=0.0, fp16=False, num_features=512)
    _a,_b = g360.load_state_dict(torch.load("/tmp/glint/glint360k_r100.pth", map_location="cpu"), strict=False)
    g360 = g360.eval().to(DEV)
    for _p in g360.parameters(): _p.requires_grad_(False)
    def g360_embed(xp, _kps=None, _theta=None):
        # DiffSwap 원본 전처리 재현: ArcFace 정렬 크롭 -> bicubic 112 -> [-1,1]
        a = arc.align(xp * 255.0, _kps, _theta) / 255.0          # 정렬된 112 크롭, [0,1]
        a = F.interpolate(a, (112, 112), mode="bicubic")
        return g360(a * 2.0 - 1.0).flatten(1)
    print(f"[g360] loaded glint360k_r100 (missing={len(_a)} unexpected={len(_b)})", flush=True)

MERGE   = os.environ.get("MERGE", "max")          # max | dlw
DLW_A   = float(os.environ.get("DLW_ALPHA","1.0"))
DLW_B0  = float(os.environ.get("DLW_BETA0","0.1"))
DLW_BS  = float(os.environ.get("DLW_BETAMAX","1.0"))
DLW_K   = int(os.environ.get("DLW_K","20"))
_EPS_D, _EPS_W = 1e-3, 1e-3
print(f"[merge] {MERGE}", flush=True)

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
        e0i=irse_embed(x).detach() if irse is not None else None
        e0f=fnet_embed(x).detach() if fnet is not None else None
        e0r=r50.embed(x*255.,kps,theta).detach() if r50 is not None else None
        e0g=g360_embed(x, kps, theta).detach() if g360 is not None else None
    def s_vae(xp): return F.cosine_similarity(grid(venc(xp)).permute(0,2,3,1)[:,lm].flatten(1), phi).mean()
    def s_arc(xp): return sum(F.cosine_similarity(arc.embed(t*255.,kps,theta).float().flatten(1), e0.float().flatten(1)).mean() for t in eot(xp))/EOT_K
    def s_irse(xp):
        return sum(F.cosine_similarity(irse_embed(t).float(), e0i.float()).mean() for t in eot(xp))/EOT_K
    def s_fnet(xp):
        return sum(F.cosine_similarity(fnet_embed(t).float(), e0f.float()).mean() for t in eot(xp))/EOT_K
    def s_r50(xp):
        return sum(F.cosine_similarity(r50.embed(t*255.,kps,theta).float().flatten(1), e0r.float().flatten(1)).mean() for t in eot(xp))/EOT_K
    def s_g360(xp):
        return sum(F.cosine_similarity(g360_embed(t, kps, theta).float(), e0g.float()).mean() for t in eot(xp))/EOT_K
    def s_net(xp): return sum(F.cosine_similarity(net_embed(t,kps,theta).float(), e0n.float()).mean() for t in eot(xp))/EOT_K
    best={"cost":float("inf"),"x":None,"sv":None,"sa":None,"sn":None,"si":None,"sf":None,"sr":None,"sg":None}; lo,hi,c=0.0,float("inf"),C_INIT; t0=time.time()
    for b in range(BSEARCH):
        x0=(x+torch.empty_like(x).uniform_(-ETA,ETA)).clamp(1e-6,1-1e-6); w=torch.atanh(2*x0-1).requires_grad_(True)
        opt=torch.optim.Adam([w],lr=LR); ok_any=False
        _hist=[]; _step=0
        for _ in range(STEPS):
            opt.zero_grad(set_to_none=True); xp=0.5*(torch.tanh(w)+1); d=xp-x
            if LAM_VAE==0:
                with torch.no_grad(): sv=s_vae(xp)      # 보고용만, 역전파 불필요
            else:
                sv=s_vae(xp)
            sa=s_arc(xp)
            if LAM_NET==0:
                with torch.no_grad(): sn=s_net(xp)      # 보고용만
            else:
                sn=s_net(xp)
            cost=(d*d).sum()
            si = s_irse(xp) if irse is not None else None
            sf = s_fnet(xp) if fnet is not None else None
            sr = s_r50(xp)  if r50  is not None else None
            sg = s_g360(xp) if g360 is not None else None
            _S=([sa] if 'glint' in ID_MODE or ID_MODE in ('max','max3','max4') else [])+[t for t in (si,sf,sr,sg) if t is not None]
            s_id=_S[0]
            for _t in _S[1:]: s_id=torch.maximum(s_id,_t)   # 성공 판정용 최악값
            _H=[torch.clamp(t-TAU_ARC,min=-KAPPA) for t in _S]
            if MERGE=="dlw" and len(_S)>1:
                _hist.append([float(h) for h in _H]); _step+=1
                _beta=min(DLW_B0+(DLW_BS-DLW_B0)*(_step/max(STEPS,1)), DLW_BS)
                _w=[]
                for _i in range(len(_S)):
                    _h=[r[_i] for r in _hist[-DLW_K:]]
                    _var=float(np.var(_h)) if len(_h)>=2 else 0.0
                    _prev=_hist[-DLW_K-1][_i] if len(_hist)>DLW_K else _h[0]
                    _dlt=(_prev-_h[-1])/(abs(_prev)+1e-8)            # 상대 개선률
                    _w.append(max(1.0/max(DLW_A*_var+_beta*(1.0+_dlt), _EPS_D), _EPS_W))
                _sw=sum(_w); _w=[v/_sw for v in _w]
                id_term=sum(_w[_i]*_H[_i] for _i in range(len(_S)))
            else:
                id_term=torch.clamp(s_id-TAU_ARC,min=-KAPPA)
            margin=(0.0 if LAM_VAE==0 else LAM_VAE*torch.clamp(sv-TAU_VAE,min=-KAPPA))+LAM_ARC*id_term+(0.0 if LAM_NET==0 else LAM_NET*torch.clamp(sn-TAU_ARC,min=-KAPPA))
            (cost+c*margin).backward(); opt.step()
            with torch.no_grad():
                _ok=((sv.item()<=TAU_VAE) or LAM_VAE==0) and ((s_id.item()<=TAU_ARC) or LAM_ARC==0) and ((sn.item()<=TAU_ARC) or LAM_NET==0)
                if _ok and float(cost)<best["cost"]:
                    best.update(cost=float(cost),x=xp.detach().clone(),sv=sv.item(),sa=sa.item(),sn=sn.item(),si=(si.item() if si is not None else None),sf=(sf.item() if sf is not None else None),sr=(sr.item() if sr is not None else None),sg=(sg.item() if sg is not None else None)); ok_any=True
        if ok_any: hi=min(hi,c); c=(lo+hi)/2
        else: lo=max(lo,c); c=(lo+hi)/2 if hi<float("inf") else c*10
        print(f"  r{b}: c={c:.3g} sv={sv.item():.3f} sa={sa.item():.3f} sn={sn.item():.3f} {'OK' if ok_any else 'fail'} ({time.time()-t0:.0f}s)",flush=True)
    xadv=best["x"] if best["x"] is not None else x; d=xadv-x
    Image.fromarray((xadv[0].permute(1,2,0).clamp(0,1).cpu().numpy()*255).round().astype("uint8")).save(outp)
    rec=dict(src=sid,tau_vae=TAU_VAE,tau_arc=TAU_ARC,s_vae=best["sv"],s_arc=best["sa"],s_net=best["sn"],s_irse=best["si"],s_fnet=best["sf"],s_r50=best["sr"],s_g360=best["sg"],id_mode=ID_MODE,merge=MERGE,
             L2=float(d.flatten().norm()),Linf=float(d.abs().max()*255),success=best["x"] is not None,secs=round(time.time()-t0))
    json.dump(rec,open(outj,"w"),indent=1); print(f"[{sid}] s_vae={best['sv']} s_arc={best['sa']} s_net={best['sn']} L2={rec['L2']:.1f} Linf={rec['Linf']:.0f} succ={rec['success']}",flush=True)
for s in srcs: run_one(s)
print("ENSEMBLE ATTACK DONE",flush=True)
