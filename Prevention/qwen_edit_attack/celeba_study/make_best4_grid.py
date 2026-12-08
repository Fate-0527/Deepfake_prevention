# -*- coding: utf-8 -*-
import csv
import matplotlib.pyplot as plt
from PIL import Image

HERE="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/"
ism = {r['id']:float(r['ISM_src']) for r in csv.DictReader(open(HERE+"results/ism_plain.csv"))}
ism_clean = {"00029":0.8196, "00112":0.3038, "00115":0.6988, "00060":0.1110}
IDS = ["00029","00112","00115","00060"]

fig,axes=plt.subplots(4,4,figsize=(12,12))
cols=["1. source","2. protected (noised)","3. swap of source","4. swap of protected"]
for j,c in enumerate(cols): axes[0,j].set_title(c,fontsize=11)
for i,sid in enumerate(IDS):
    panels=[("sources_ffhq",""),("protected","_plain"),("swaps_clean","_clean"),("swaps","_plain")]
    for j,(folder,suffix) in enumerate(panels):
        p = HERE+f"{folder}/{sid}{suffix}.png"
        ax=axes[i,j]; ax.imshow(Image.open(p))
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    ic, ip = ism_clean[sid], ism[sid]
    axes[i,2].set_xlabel(f"ISM={ic:+.3f}", fontsize=9, color=("green" if ic<0.30 else "red"))
    axes[i,3].set_xlabel(f"ISM={ip:+.3f}\nprotected", fontsize=9, color="green")
    axes[i,0].set_ylabel(f"{sid}", fontsize=10, rotation=0, labelpad=35, va="center")

plt.tight_layout()
out=HERE+"results/best4_grid_v2.png"
plt.savefig(out, dpi=120, bbox_inches="tight")
print("saved ->", out)
