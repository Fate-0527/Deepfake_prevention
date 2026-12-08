# -*- coding: utf-8 -*-
import csv
import matplotlib.pyplot as plt
from PIL import Image

HERE="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/"
ism = {r['id']:float(r['ISM_src']) for r in csv.DictReader(open(HERE+"results/ism_plain.csv"))}
ism_clean = {"00087":0.3268, "00055":0.0566, "00196":0.8610, "00145":0.6525}  # swap(clean source) vs true source
IDS = [("00087","F"),("00055","F"),("00196","M"),("00145","M")]

fig,axes=plt.subplots(4,4,figsize=(12,12))
cols=["1. source","2. protected (noised)","3. swap of source","4. swap of protected"]
for j,c in enumerate(cols): axes[0,j].set_title(c,fontsize=11)
for i,(sid,sex) in enumerate(IDS):
    panels=[("sources_ffhq",""),("protected","_plain"),("swaps_clean","_clean"),("swaps","_plain")]
    for j,(folder,suffix) in enumerate(panels):
        p = HERE+f"{folder}/{sid}{suffix}.png"
        ax=axes[i,j]; ax.imshow(Image.open(p))
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    ic, ip = ism_clean[sid], ism[sid]
    tagp = "protected" if ip<0.30 else "FAILED"
    colorp = "green" if ip<0.30 else "red"
    axes[i,2].set_xlabel(f"ISM={ic:+.3f}", fontsize=9, color=("green" if ic<0.30 else "red"))
    axes[i,3].set_xlabel(f"ISM={ip:+.3f}\n{tagp}", fontsize=9, color=colorp)
    axes[i,0].set_ylabel(f"{sid} ({sex})", fontsize=10, rotation=0, labelpad=45, va="center")

plt.tight_layout()
out=HERE+"results/gender_gap_grid.png"
plt.savefig(out, dpi=120, bbox_inches="tight")
print("saved ->", out)
