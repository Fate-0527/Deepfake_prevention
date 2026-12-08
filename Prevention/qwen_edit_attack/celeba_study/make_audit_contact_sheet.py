# -*- coding: utf-8 -*-
"""Contact sheet of every FFHQ source used in the 110-image study, for a manual minor-safety
audit (insightface age estimates are unreliable -- confirmed wrong on 2 known child images).
Run (protect_image env): python celeba_study/make_audit_contact_sheet.py
"""
import csv, os, json
import matplotlib.pyplot as plt
from PIL import Image

HERE=os.path.dirname(os.path.abspath(__file__))
meta=json.load(open(os.path.join(HERE,"masks_ffhq","meta_all.json")))
ids=sorted([r["id"] for r in csv.DictReader(open(os.path.join(HERE,"results","ism_plain.csv")))])

ncols=10
nrows=-(-len(ids)//ncols)
fig,axes=plt.subplots(nrows,ncols,figsize=(ncols*1.6,nrows*1.8))
axes=axes.flatten()
for i,sid in enumerate(ids):
    ax=axes[i]
    p=os.path.join(HERE,"sources_ffhq",f"{sid}.png")
    ax.imshow(Image.open(p))
    age=meta.get(sid,{}).get("age","?")
    ax.set_title(f"{sid}\nage_est={age}", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
for j in range(len(ids),len(axes)): axes[j].axis("off")

plt.tight_layout()
out=os.path.join(HERE,"results","audit_contact_sheet.png")
plt.savefig(out, dpi=130, bbox_inches="tight")
print("saved ->", out, f"  ({len(ids)} images)")
