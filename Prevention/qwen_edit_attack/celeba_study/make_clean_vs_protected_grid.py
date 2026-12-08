# -*- coding: utf-8 -*-
"""Source | swap(clean/unprotected) | swap(protected) side by side, with ISM_src for both.
Run (protect_image env): python celeba_study/make_clean_vs_protected_grid.py
"""
import csv, os
import matplotlib.pyplot as plt
from PIL import Image

HERE=os.path.dirname(os.path.abspath(__file__))
IDS=["00017","00097","00196"]
ism_prot={r["id"]:float(r["ISM_src"]) for r in csv.DictReader(open(os.path.join(HERE,"results","ism_plain.csv")))}
ism_clean={"00017":0.6170,"00097":0.4315,"00196":0.8610}  # from score_clean_swaps.py

fig,axes=plt.subplots(len(IDS),3,figsize=(9,3*len(IDS)))
cols=["source (original)","swap of CLEAN source\n(no protection)","swap of PROTECTED source"]
for j,c in enumerate(cols): axes[0,j].set_title(c,fontsize=10)
for i,sid in enumerate(IDS):
    src=Image.open(os.path.join(HERE,"sources_ffhq",f"{sid}.png"))
    clean=Image.open(os.path.join(HERE,"swaps_clean",f"{sid}_clean.png"))
    prot=Image.open(os.path.join(HERE,"swaps",f"{sid}_plain.png"))
    for j,im in enumerate([src,clean,prot]):
        ax=axes[i,j]; ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    c_ism=ism_clean[sid]; p_ism=ism_prot[sid]
    axes[i,1].set_xlabel(f"ISM_src={c_ism:.3f}\n{'protected' if c_ism<0.30 else 'NOT protected'}",
                          fontsize=9, color=("green" if c_ism<0.30 else "red"))
    axes[i,2].set_xlabel(f"ISM_src={p_ism:.3f}  (Δ={p_ism-c_ism:+.3f})\n{'protected' if p_ism<0.30 else 'NOT protected'}",
                          fontsize=9, color=("green" if p_ism<0.30 else "red"))
    axes[i,0].set_ylabel(f"id {sid}", fontsize=10, rotation=0, labelpad=40, va="center")

plt.tight_layout()
out=os.path.join(HERE,"results","clean_vs_protected_grid.png")
plt.savefig(out, dpi=120, bbox_inches="tight")
print("saved ->", out)
