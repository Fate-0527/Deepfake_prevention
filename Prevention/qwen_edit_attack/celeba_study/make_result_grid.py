# -*- coding: utf-8 -*-
"""Grid of source | protected | swap for 10 IDs spanning the ISM_src range,
so the FFHQ synthesis results can be eyeballed at once.
Run (any env with PIL+matplotlib, e.g. protect_image): python celeba_study/make_result_grid.py
"""
import csv, os
import matplotlib.pyplot as plt
from PIL import Image

HERE=os.path.dirname(os.path.abspath(__file__))
rows=sorted(csv.DictReader(open(os.path.join(HERE,"results","ism_plain.csv"))), key=lambda r: float(r["ISM_src"]))
n=len(rows)
idxs=[round(i*(n-1)/9) for i in range(10)]
picked=[rows[i] for i in idxs]

fig,axes=plt.subplots(len(picked),3,figsize=(9,3*len(picked)))
cols=["source (original)","protected","swap output"]
for j,c in enumerate(cols): axes[0,j].set_title(c,fontsize=11)
for i,r in enumerate(picked):
    sid=r["id"]; ism=float(r["ISM_src"]); prot=r["protected"]=="True"
    paths=[os.path.join(HERE,"sources_ffhq",f"{sid}.png"),
           os.path.join(HERE,"protected",f"{sid}_plain.png"),
           os.path.join(HERE,"swaps",f"{sid}_plain.png")]
    for j,p in enumerate(paths):
        ax=axes[i,j]; ax.imshow(Image.open(p)); ax.axis("off")
    tag="PROTECTED" if prot else "FAILED"
    axes[i,0].set_ylabel(f"{sid}\nISM={ism:.3f}\n{tag}", fontsize=9, rotation=0, labelpad=55, va="center",
                          color=("green" if prot else "red"))
    axes[i,0].axis("on"); axes[i,0].set_xticks([]); axes[i,0].set_yticks([])
    for spine in axes[i,0].spines.values(): spine.set_visible(False)

plt.tight_layout()
out=os.path.join(HERE,"results","ffhq_synthesis_grid.png")
plt.savefig(out, dpi=110, bbox_inches="tight")
print("saved ->", out)
