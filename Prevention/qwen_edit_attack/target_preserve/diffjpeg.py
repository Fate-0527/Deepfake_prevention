# -*- coding: utf-8 -*-
"""Compact differentiable JPEG (4:4:4, straight-through rounding) for EOT robustness.
diff_jpeg(x, quality): x=(1,3,H,W) in [0,1], H,W divisible by 8 -> jpeg-degraded (1,3,H,W)."""
import torch

_QY=torch.tensor([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],
[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],
[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]],dtype=torch.float32)
_QC=torch.tensor([[17,18,24,47,99,99,99,99],[18,21,26,66,99,99,99,99],
[24,26,56,99,99,99,99,99],[47,66,99,99,99,99,99,99],[99,99,99,99,99,99,99,99],
[99,99,99,99,99,99,99,99],[99,99,99,99,99,99,99,99],[99,99,99,99,99,99,99,99]],dtype=torch.float32)

def _dctmat(dev):
    n=torch.arange(8,device=dev).float()
    k=n[:,None]; nn=n[None,:]
    D=torch.cos(torch.pi*(2*nn+1)*k/16)*torch.sqrt(torch.where(k==0,torch.tensor(1/8,device=dev),torch.tensor(2/8,device=dev)))
    return D

def _qscale(Q,quality):
    s=5000.0/quality if quality<50 else 200.0-2.0*quality
    return torch.clamp(torch.floor((Q*s+50)/100),min=1.0)

def _blocks(ch):      # (1,1,H,W)->(1,1,hb,wb,8,8)
    _,_,H,W=ch.shape; hb,wb=H//8,W//8
    return ch.reshape(1,1,hb,8,wb,8).permute(0,1,2,4,3,5)
def _unblocks(B,H,W): # inverse
    hb,wb=H//8,W//8
    return B.permute(0,1,2,4,3,5).reshape(1,1,H,W)

def _rgb2ycbcr(x):    # x 0..255
    R,G,B=x[:,0],x[:,1],x[:,2]
    Y=0.299*R+0.587*G+0.114*B
    Cb=128-0.168736*R-0.331264*G+0.5*B
    Cr=128+0.5*R-0.418688*G-0.081312*B
    return torch.stack([Y,Cb,Cr],1)
def _ycbcr2rgb(x):
    Y,Cb,Cr=x[:,0],x[:,1],x[:,2]
    R=Y+1.402*(Cr-128); G=Y-0.344136*(Cb-128)-0.714136*(Cr-128); B=Y+1.772*(Cb-128)
    return torch.stack([R,G,B],1)

def diff_jpeg(x, quality=75):
    dev=x.device; D=_dctmat(dev)
    qy=_qscale(_QY.to(dev),quality); qc=_qscale(_QC.to(dev),quality)
    y=_rgb2ycbcr(x*255.0); _,_,H,W=x.shape; out=[]
    for c in range(3):
        Q=qy if c==0 else qc
        B=_blocks(y[:,c:c+1])-128.0
        F=torch.einsum('ij,...jk,lk->...il',D,B,D)
        Fr=F/Q; Fr=Fr+(torch.round(Fr)-Fr).detach()          # straight-through round
        Bq=torch.einsum('ij,...il,lk->...jk',D,Fr*Q,D)+128.0  # IDCT: D^T (F) D
        out.append(_unblocks(Bq,H,W))
    return (_ycbcr2rgb(torch.cat(out,1))/255.0).clamp(0,1)

if __name__=="__main__":
    import numpy as np, os, io
    from PIL import Image
    p="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/target_preserve/protected/protect_eot_eps016.png"
    im=Image.open(p).convert("RGB"); W,H=im.size; W-=W%8; H-=H%8; im=im.crop((0,0,W,H))
    x=torch.from_numpy(np.array(im).astype("float32")/255.).permute(2,0,1)[None].cuda()
    for q in [50,75]:
        dj=diff_jpeg(x,q)
        buf=io.BytesIO(); im.save(buf,format="JPEG",quality=q); pil=Image.open(buf).convert("RGB")
        xp=torch.from_numpy(np.array(pil).astype("float32")/255.).permute(2,0,1)[None].cuda()
        mse_dj=(dj-x).pow(2).mean().item(); mse_pil=(xp-x).pow(2).mean().item()
        agree=(dj-xp).abs().mean().item()*255
        print(f"q={q}: diffjpeg MSE-from-orig={mse_dj:.5f}  PIL MSE={mse_pil:.5f}  |diffjpeg-PIL| meanL1={agree:.2f}/255")
