# -*- coding: utf-8 -*-
"""Render 2x4 master comparison grid for Pure CW vs Bounded CW (eps=8) vs Bounded CW (eps=16)."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

DIR = "/tmp/cw_eps8_comparison"
OUT_GRID = "/tmp/cw_eps8_comparison/pure_vs_bounded_eps8_eps16_grid.png"

clean_p = f"{DIR}/clean.png"
pure_p = f"{DIR}/pure.png"
b8_p = f"{DIR}/bounded_8.png"
b16_p = f"{DIR}/bounded_16.png"

clean = np.array(Image.open(clean_p).convert("RGB"))
pure = np.array(Image.open(pure_p).convert("RGB"))
b8 = np.array(Image.open(b8_p).convert("RGB"))
b16 = np.array(Image.open(b16_p).convert("RGB"))

# Compute absolute diff maps (magnified 5x for visual clarity)
diff_pure = np.clip(np.abs(pure.astype(float) - clean.astype(float)) * 5.0, 0, 255).astype(np.uint8)
diff_8 = np.clip(np.abs(b8.astype(float) - clean.astype(float)) * 5.0, 0, 255).astype(np.uint8)
diff_16 = np.clip(np.abs(b16.astype(float) - clean.astype(float)) * 5.0, 0, 255).astype(np.uint8)
diff_zero = np.zeros_like(clean)

fig, axes = plt.subplots(2, 4, figsize=(20, 10), facecolor="#111118")

items_row1 = [
    (clean, "Clean Original Source\n(PSNR: ∞, Linf: 0)"),
    (pure, "Pure C&W (No Bound)\nPSNR: 27.99 dB | Linf: 201.0/255 (Spike!)"),
    (b8, "Bounded C&W (EPS = 8/255)\nPSNR: 34.13 dB | Linf: 8.0/255 (Ultra Clean)"),
    (b16, "Bounded C&W (EPS = 16/255)\nPSNR: 30.99 dB | Linf: 16.0/255 (Balanced)"),
]

items_row2 = [
    (diff_zero, "Clean Baseline\n(Residual Noise: 0)"),
    (diff_pure, "Pure C&W Noise Map (5x)\n[Severe Localized Landmark Artifacts]"),
    (diff_8, "Bounded C&W (EPS=8) Noise Map (5x)\n[Imperceptible, Near Zero Noise]"),
    (diff_16, "Bounded C&W (EPS=16) Noise Map (5x)\n[Uniform, Smooth Perturbation]"),
]

for col in range(4):
    # Row 1: Protected Image
    img, title = items_row1[col]
    axes[0, col].imshow(img)
    axes[0, col].set_title(title, color="#00ffcc" if col >= 2 else ("#ff4444" if col == 1 else "#ffffff"), fontsize=13, fontweight="bold", pad=12)
    axes[0, col].axis("off")
    
    # Row 2: Noise Map
    img2, title2 = items_row2[col]
    axes[1, col].imshow(img2)
    axes[1, col].set_title(title2, color="#00ffcc" if col >= 2 else ("#ff4444" if col == 1 else "#aaaaaa"), fontsize=12, pad=10)
    axes[1, col].axis("off")

plt.tight_layout(pad=2.5)
plt.savefig(OUT_GRID, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Successfully saved grid to {OUT_GRID}", flush=True)
