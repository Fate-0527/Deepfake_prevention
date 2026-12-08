# -*- coding: utf-8 -*-
"""800 vs 1600 을 확대해 직접 비교. 얼굴 중앙 96x96 을 3배로 키운다."""
import os
import numpy as np
from PIL import Image, ImageDraw

E = "/data2/deepfake/exp256"
ids = [l.strip() for l in open(f"{E}/pilot/ids_pilot.txt")][:4]
conds = [("T0", "T0 현행 200"), ("G1", "400"), ("G3", "800"), ("G4", "1600")]
C, Z = 96, 3            # 중앙 96px 를 3배
S = C * Z
PAD, LAB = 6, 26
cols = 1 + 2 * len(conds)
W = cols * (S + PAD) + PAD
H = LAB + len(ids) * (S + PAD) + PAD
cv = Image.new("RGB", (W, H), (24, 24, 28))
dr = ImageDraw.Draw(cv)
for k, h in enumerate(["원본"] + [t for _, t in conds for t in (t, "diff x10")]):
    dr.text((PAD + k * (S + PAD) + 4, 7), h, fill=(235, 235, 240))

o = (256 - C) // 2
for r, sid in enumerate(ids):
    y = LAB + r * (S + PAD) + PAD
    a = np.asarray(Image.open(f"{E}/pilot/src256/{sid}.png").convert("RGB"), np.float32)
    crop = lambda x: Image.fromarray(x[o:o+C, o:o+C].astype(np.uint8)).resize((S, S), Image.NEAREST)
    cv.paste(crop(a), (PAD, y))
    for k, (c, _) in enumerate(conds):
        p = f"{E}/tau/{c}/{sid}.png"
        x = PAD + (1 + 2 * k) * (S + PAD)
        if not os.path.exists(p):
            continue
        b = np.asarray(Image.open(p).convert("RGB"), np.float32)
        cv.paste(crop(b), (x, y))
        cv.paste(crop(np.clip(np.abs(a - b) * 10, 0, 255)), (x + S + PAD, y))
cv.save(f"{E}/results/grid_zoom.png")
print(f"저장 {E}/results/grid_zoom.png  ({cv.size[0]}x{cv.size[1]})  중앙 {C}px 를 {Z}배 확대")
