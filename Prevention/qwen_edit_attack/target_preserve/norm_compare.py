# -*- coding: utf-8 -*-
"""Exact perturbation norms (L2 / Linf / RMS) of each protected image vs the clean source,
paired with the swap-output ISM_src. Shows PGD (budget-saturating) vs true CW (minimal-norm)."""
import os, csv, numpy as np
from PIL import Image
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
PROTD=os.path.join(HERE,"protected")
src=Image.open(ROOT+"data/source.webp").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
x=np.asarray(src.resize((vw,vh)),dtype=np.float64)/255.

ism={r[0]:r[1] for r in list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:]}
ROWS=[("PGD-L∞  ε16 (no EOT)","protect_eps016.png","swap_protect_eps016.png"),
      ("PGD-L∞  ε32 (EOT+JPEG)","protect_eotj_eps032.png","swap_protect_eotj_eps032.png"),
      ("PGD-L∞  ε64 (EOT+JPEG)","protect_eotj_eps064.png","swap_protect_eotj_eps064.png"),
      ("TRUE CW-L2  τ=-0.1","protect_cw_tau-0.10.png","swap_protect_cw_tau-0.10.png")]
print(f"{'method':26s}{'L2':>9}{'Linf/255':>10}{'RMS/255':>9}{'ISM_src':>9}")
print("-"*63)
for lab,pf,sf in ROWS:
    p=os.path.join(PROTD,pf)
    if not os.path.exists(p): print(f"{lab:26s}  (missing {pf})"); continue
    xa=np.asarray(Image.open(p).convert("RGB"),dtype=np.float64)/255.
    d=xa-x
    l2=np.sqrt((d**2).sum()); linf=np.abs(d).max()*255; rms=np.sqrt((d**2).mean())*255
    print(f"{lab:26s}{l2:9.1f}{linf:10.1f}{rms:9.2f}{ism.get(sf,'-'):>9}")
print(f"\nbaseline (no protection) ISM_src = {ism.get('baseline_clean.png','-')}   |  threshold 0.30")
