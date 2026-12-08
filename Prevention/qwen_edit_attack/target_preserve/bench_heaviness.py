# -*- coding: utf-8 -*-
"""Quantify the COMPUTE COST ('heaviness') of each face-mask method, beyond the shared
landmark detector (both methods need 5 landmarks anyway, so that cost cancels).
  parsing  : forward a segmentation CNN (SegFormer MiT-B5 / BiSeNet-ResNet18)
  arcface  : SimilarityTransform(5 pts) -> inverse-warp a template ellipse -> point-in-poly
Metrics: params, conv+linear MACs (hook-counted), CPU latency, (optional) GPU latency+VRAM.
Run CPU-only:  DEV=cpu python target_preserve/bench_heaviness.py
Run with GPU:  DEV=cuda CUDA_VISIBLE_DEVICES=1 python target_preserve/bench_heaviness.py
"""
import os, time, numpy as np, torch, torch.nn as nn
DEV=os.environ.get("DEV","cpu")
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.dirname(os.path.abspath(__file__))
RES=512  # both parsers run on a 512x512 crop (SegformerImageProcessor default / BiSeNet standard)
NREP=int(os.environ.get("NREP","30"))

def count_macs(model, inp):
    """MACs for Conv2d + Linear via forward hooks (exact for BiSeNet; SegFormer attention
    QK/AV batched-matmuls are functional, not counted -> reported as conv+linear MACs)."""
    tot=[0]; hs=[]
    def conv_hook(m,i,o):
        oh,ow=o.shape[-2:]; tot[0]+=m.in_channels*m.out_channels*m.kernel_size[0]*m.kernel_size[1]*oh*ow/ m.groups
    def lin_hook(m,i,o):
        tot[0]+=m.in_features*m.out_features*int(np.prod(o.shape[:-1]))
    for mod in model.modules():
        if isinstance(mod,nn.Conv2d): hs.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod,nn.Linear): hs.append(mod.register_forward_hook(lin_hook))
    with torch.no_grad(): model(inp)
    for h in hs: h.remove()
    return tot[0]

def bench_module(model, inp):
    model=model.to(DEV).eval(); inp=inp.to(DEV)
    p=sum(x.numel() for x in model.parameters())
    macs=count_macs(model, inp)
    with torch.no_grad():
        for _ in range(3): model(inp)                       # warmup
        if DEV.startswith("cuda"):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0=time.time()
        for _ in range(NREP): out=model(inp)
        if DEV.startswith("cuda"): torch.cuda.synchronize()
        dt=(time.time()-t0)/NREP*1000
    vram=torch.cuda.max_memory_allocated()/1e6 if DEV.startswith("cuda") else 0.0
    return p, macs, dt, vram

print(f"device={DEV}  input={RES}x{RES}  reps={NREP}\n")
rows=[]

# --- SegFormer MiT-B5 (jonathandinu/face-parsing) ---
try:
    from transformers import SegformerForSemanticSegmentation
    seg=SegformerForSemanticSegmentation.from_pretrained("jonathandinu/face-parsing")
    class SegWrap(nn.Module):
        def __init__(s,m): super().__init__(); s.m=m
        def forward(s,x): return s.m(pixel_values=x).logits
    inp=torch.randn(1,3,RES,RES)
    p,macs,dt,vram=bench_module(SegWrap(seg), inp)
    rows.append(("SegFormer MiT-B5",p,macs,dt,vram)); print(f"SegFormer: {p/1e6:.1f}M params, {macs/1e9:.1f} GMac, {dt:.1f} ms, {vram:.0f} MB")
except Exception as e:
    print("SegFormer FAILED:",repr(e)[:200])

# --- BiSeNet ResNet18 (zllrunning) ---
try:
    from bisenet_model import BiSeNet
    bnet=BiSeNet(19)
    inp=torch.randn(1,3,RES,RES)
    p,macs,dt,vram=bench_module(bnet, inp)
    rows.append(("BiSeNet ResNet18",p,macs,dt,vram)); print(f"BiSeNet:   {p/1e6:.1f}M params, {macs/1e9:.1f} GMac, {dt:.1f} ms, {vram:.0f} MB")
except Exception as e:
    print("BiSeNet FAILED:",repr(e)[:200])

# --- ArcFace inverse-warp mask (no network) ---
from skimage import transform as trans
from matplotlib.path import Path
VW,VH=896,1184; LH,LW=VH//8,VW//8
kps=np.load(ROOT+"data/source_kps_vae.npy").astype(np.float32)
ARC=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]],np.float32)
gx,gy=np.meshgrid(np.arange(LW)*8+4, np.arange(LH)*8+4); grid=np.stack([gx.ravel(),gy.ravel()],1)
def arcface_mask():
    tf=trans.SimilarityTransform(); tf.estimate(kps,ARC); Minv=np.linalg.inv(tf.params)
    t=np.linspace(0,2*np.pi,240); tpl=np.stack([56+52*np.cos(t),60+60*np.sin(t)],1).astype(np.float32)
    poly=(Minv@np.concatenate([tpl,np.ones((len(tpl),1),np.float32)],1).T).T[:,:2]
    return Path(poly).contains_points(grid).reshape(LH,LW)
for _ in range(3): arcface_mask()
t0=time.time()
for _ in range(NREP): m=arcface_mask()
dt=(time.time()-t0)/NREP*1000
# analytic MAC estimate: SVD of 2x2 (~1e2) + 240x3 matmul (~2e3) + contains_points 16576 pts (~1e5)
macs_arc=int(2*240*3 + LH*LW*8)  # dominated by point-in-polygon crossing tests
rows.append(("ArcFace warp (no net)",0,macs_arc,dt,0.0)); print(f"ArcFace:   0 params, {macs_arc/1e9:.6f} GMac, {dt:.3f} ms, 0 MB")

# --- summary ---
print("\n"+"="*74)
print(f"{'method':24s}{'params':>10s}{'GMac':>10s}{'ms':>10s}{'VRAM MB':>10s}{'x vs arcface':>12s}")
arc=[r for r in rows if r[0].startswith('ArcFace')][0]
for name,p,macs,dt,vram in rows:
    xr = macs/max(arc[2],1)
    print(f"{name:24s}{p/1e6:>9.1f}M{macs/1e9:>10.3f}{dt:>10.3f}{vram:>10.0f}{xr:>11.0f}x")
import json; json.dump([{"m":r[0],"params":r[1],"macs":r[2],"ms":r[3],"vram":r[4]} for r in rows],
                       open(os.path.join(HERE,"bench_heaviness.json"),"w"))
print("\nsaved bench_heaviness.json")
