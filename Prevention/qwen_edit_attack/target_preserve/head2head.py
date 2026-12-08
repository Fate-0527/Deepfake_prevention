# -*- coding: utf-8 -*-
"""Fair head-to-head at matched noise budget: CW+EOT vs PGD-EOTJ (both EOT'd, ~same L2).
Norms (incl. perceptual median) + ISM across all recompression conditions."""
import os, csv, numpy as np
from PIL import Image
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
PROTD=os.path.join(HERE,"protected")
ism={r[0]:float(r[1]) for r in list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:] if r[1] not in('-','')}
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
x=np.asarray(src.resize((vw,vh)),dtype=np.float64)/255.
kps=np.load(ROOT+"data/source_kps_vae.npy")
x0,y0=kps.min(0); x1,y1=kps.max(0); fw=x1-x0; fh=y1-y0
bx0=int(max(0,x0-0.9*fw)); bx1=int(min(vw,x1+0.9*fw)); by0=int(max(0,y0-1.3*fh)); by1=int(min(vh,y1+1.1*fh))

M=[("PGD-EOTJ ε32","protect_eotj_eps032","swap_protect_eotj_eps032"),
   ("CW+EOT τ=−0.3","protect_cweot_tau-0.30","swap_protect_cweot_tau-0.30")]
CONDS=[("clean",""),("jpeg75","_jpeg75"),("jpeg50","_jpeg50"),("resize","_rs")]

print(f"{'method':16s}{'L2':>7}{'p50':>6}{'p90':>6}{'Linf':>6}{'RMS':>7}   |" + "".join(f"{c:>9}" for c,_ in CONDS) + f"{'worst':>8}{'mean':>7}")
print("-"*104)
res={}
for lab,pf,sf in M:
    xp=np.asarray(Image.open(os.path.join(PROTD,pf+".png")).convert("RGB"),dtype=np.float64)/255.
    d=xp-x; ad=np.abs(d)*255.; adf=ad[by0:by1,bx0:bx1].ravel()
    L2=np.sqrt((d**2).sum()); p50=np.percentile(adf,50); p90=np.percentile(adf,90)
    linf=ad.max(); rms=np.sqrt(((d*255)**2).mean())
    vals=[ism.get(sf+suf+".png",np.nan) for _,suf in CONDS]
    res[lab]=vals
    print(f"{lab:16s}{L2:7.1f}{p50:6.0f}{p90:6.0f}{linf:6.0f}{rms:7.2f}   |" +
          "".join(f"{v:9.4f}" for v in vals) + f"{max(vals):8.4f}{np.mean(vals):7.4f}")
print(f"\n무보호 baseline ISM_src = {ism['baseline_clean.png']:.4f}   |  동일인 임계 0.30")
a,b=res["PGD-EOTJ ε32"],res["CW+EOT τ=−0.3"]
print(f"임계 0.30 넘는 조건 수 —  PGD-EOTJ: {sum(v>=0.30 for v in a)}/4   CW+EOT: {sum(v>=0.30 for v in b)}/4")
