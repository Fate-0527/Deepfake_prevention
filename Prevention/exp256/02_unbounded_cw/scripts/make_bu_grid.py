# -*- coding: utf-8 -*-
"""bounded CW vs original(무제약) CW 비교 그리드.
전환 이유는 "L∞ 상한이 섭동을 조밀하게 만든다"는 것이다. bounded 는 모든 화소를
상한까지 쓰는 해로 몰리고, 무제약은 필요한 곳에만 몰고 나머지를 깨끗이 둔다.
그래서 L∞ 는 bounded 가 작은데 지각 품질은 무제약이 좋다 — 그걸 눈으로 보인다.
"""
import os, sys, json, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
sid = sys.argv[1] if len(sys.argv) > 1 else "img00004931"
COLS = [("ORIG", None, "원본"),
        ("T0",     "bounded",   "bounded ε=8\n200스텝"),
        ("G3",     "bounded",   "bounded ε=8\n800스텝"),
        ("UB_t80", "unbounded", "original CW\nτv=0.80"),
        ("UB_t95", "unbounded", "original CW\nτv=0.95")]
CROP, ZOOM, AMP = 96, 3, 10

def font(sz, bold=True):
    for p in ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz)
            except Exception: pass
    return ImageFont.load_default()

orig = np.asarray(Image.open(f"{E}/pilot/src256/{sid}.png").convert("RGB"), np.float32)
H, W = orig.shape[:2]
y0, x0 = (H - CROP) // 2, (W - CROP) // 2
CW_, PAD, TOP = CROP*ZOOM, 14, 150

cells = []
for tag, kind, lab in COLS:
    if tag == "ORIG":
        a = orig
    else:
        p = f"{E}/tau/{tag}/{sid}.png"
        if not os.path.exists(p): continue
        a = np.asarray(Image.open(p).convert("RGB"), np.float32)
    d = np.abs(a - orig)
    cells.append((tag, kind, lab, a, d))

Wtot = len(cells)*(CW_+PAD) + PAD
Htot = TOP + 3*CW_ + 3*PAD + PAD
cv = Image.new("RGB", (Wtot, Htot), (20, 20, 24))
dr = ImageDraw.Draw(cv)
f1, f2, f3 = font(21), font(14), font(13)

for i, (tag, kind, lab, a, d) in enumerate(cells):
    x = PAD + i*(CW_+PAD)
    col = (255,255,255) if kind is None else ((255,170,120) if kind=="bounded" else (140,220,255))
    dr.multiline_text((x, 8), lab, font=f1, fill=col, spacing=3)
    if tag != "ORIG":
        info = (f"L2={np.sqrt((d**2).sum())/255:.2f}   L∞={d.max():.0f}\n"
                f"평균|d|={d.mean():.2f}\n"
                f">2/255: {100*(d>2).mean():.1f}%\n"
                f">8/255: {100*(d>8).mean():.2f}%")
    else:
        info = "기준"
    dr.multiline_text((x, 62), info, font=f2, fill=(170,180,200), spacing=3)
    y = TOP
    cv.paste(Image.fromarray(a.astype(np.uint8)).resize((CW_,CW_), Image.LANCZOS), (x,y))
    y += CW_ + PAD
    cv.paste(Image.fromarray(a[y0:y0+CROP, x0:x0+CROP].astype(np.uint8)).resize(
        (CW_,CW_), Image.NEAREST), (x,y))
    y += CW_ + PAD
    cv.paste(Image.fromarray(np.clip(d*AMP,0,255).astype(np.uint8)).resize(
        (CW_,CW_), Image.NEAREST), (x,y))

out = f"{E}/results/grid_bounded_vs_original.png"
cv.save(out); print("->", out, cv.size)
