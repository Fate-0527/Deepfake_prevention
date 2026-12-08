import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""Visual comparison grids (images, not numbers) for the Qwen headswap protection.

Outputs (into results/):
  cmp_headswap.png : [source, target -> clean swap] vs [protected, target -> protected swap]
  cmp_source.png   : source vs protected source (+ amplified perturbation)
  cmp_ablation.png : channel-ablation swaps (baseline / no-VLM-source / no-VAE-source)
Paths are resolved relative to the workspace root (parent of this file's dir), so it
works after the files are reorganized into subdirectories.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

FB = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE) if os.path.basename(HERE) in ("eval", "scripts", "attack", "probe", "pipeline") else HERE
def P(*parts):
    """resolve a file: try data/, results/, then root."""
    name = os.path.join(*parts)
    for base in (os.path.join(ROOT, "data"), os.path.join(ROOT, "results"), ROOT):
        cand = os.path.join(base, name)
        if os.path.exists(cand):
            return cand
    return os.path.join(ROOT, name)

def load(name, size=384):
    img = Image.open(P(name)).convert("RGB")
    return img.resize((size, int(size*img.size[1]/img.size[0])))

def panel(ax, img, title):
    ax.imshow(img); ax.axis("off")
    ax.set_title(title, fontproperties=FB, fontsize=13)

OUT = os.path.join(ROOT, "results"); os.makedirs(OUT, exist_ok=True)

# ---------- 1) headswap comparison ----------
try:
    src   = load("source.webp"); tgt = load("target.jpg")
    prot  = load("protected_source_cw.jpg")
    rc    = load("result_clean.png"); rp = load("result_protected.png")
    fig, ax = plt.subplots(2, 3, figsize=(13, 9))
    panel(ax[0,0], src,  "① 원본 소스")
    panel(ax[0,1], tgt,  "② 타겟")
    panel(ax[0,2], rc,   "→ 합성 결과 (보호 X)")
    panel(ax[1,0], prot, "① 보호된 소스 (CW)")
    panel(ax[1,1], tgt,  "② 타겟")
    panel(ax[1,2], rp,   "→ 합성 결과 (보호 O)")
    fig.suptitle("Headswap 비교 :  원본 소스 vs 보호 소스", fontproperties=FB, fontsize=17)
    fig.tight_layout(rect=[0,0,1,0.96])
    fig.savefig(os.path.join(OUT, "cmp_headswap.png"), dpi=110); plt.close(fig)
    print("saved results/cmp_headswap.png")
except Exception as e:
    print("skip cmp_headswap:", e)

# ---------- 1.1) source vs protected source ----------
try:
    s = np.asarray(load("source.webp")).astype(float)
    p = np.asarray(load("protected_source_cw.jpg").resize(load("source.webp").size)).astype(float)
    diff = np.clip(np.abs(p - s) * 10, 0, 255).astype("uint8")   # amplified x10
    fig, ax = plt.subplots(1, 3, figsize=(13, 5))
    panel(ax[0], s.astype("uint8"), "원본 소스")
    panel(ax[1], p.astype("uint8"), "보호된 소스 (CW)")
    panel(ax[2], diff, "섭동(차이) ×10 증폭")
    fig.suptitle("원본 소스 vs 보호된 소스 (비가시성 확인)", fontproperties=FB, fontsize=16)
    fig.tight_layout(rect=[0,0,1,0.93])
    fig.savefig(os.path.join(OUT, "cmp_source.png"), dpi=110); plt.close(fig)
    print("saved results/cmp_source.png")
except Exception as e:
    print("skip cmp_source:", e)

# ---------- channel ablation ----------
try:
    fig, ax = plt.subplots(1, 3, figsize=(13, 5))
    panel(ax[0], load("ablate_baseline.png"),   "baseline\nVLM(소스)+VAE(소스)")
    panel(ax[1], load("ablate_no_VLM_src.png"), "VLM 채널 제거\nVLM(타겟)+VAE(소스)")
    panel(ax[2], load("ablate_no_VAE_src.png"), "VAE 채널 제거\nVLM(소스)+VAE(타겟)")
    fig.suptitle("채널 절제(ablation) : 정체성을 나르는 주채널은?", fontproperties=FB, fontsize=16)
    fig.tight_layout(rect=[0,0,1,0.92])
    fig.savefig(os.path.join(OUT, "cmp_ablation.png"), dpi=110); plt.close(fig)
    print("saved results/cmp_ablation.png")
except Exception as e:
    print("skip cmp_ablation:", e)
