# -*- coding: utf-8 -*-
"""confirm20 육안 판정 그리드: 행=이미지 20장, 열=원본 + τ 후보 4칸. 원본 크기(256) 그대로 붙인다(리샘플 없음)."""
import json, numpy as np
from PIL import Image, ImageDraw, ImageFont
E = "/data2/deepfake/exp256"; R = f"{E}/runs/confirm20"
ids = [l.strip() for l in open(f"{R}/ids_main.txt") if l.strip()]
COLS = [("원본", None), ("0.85/0.75", "C_V085_I075"), ("0.75/0.70", "C_V075_I070"),
        ("0.70/0.65", "C_V070_I065"), ("0.65/0.65", "C_V065_I065")]
def font(sz):
    try: return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", sz, index=1)
    except Exception: return ImageFont.load_default()
f1, f2 = font(20), font(14)
S, PAD, TXT, HDR, LAB = 256, 8, 20, 36, 120
W = LAB + len(COLS) * (S + PAD); H = HDR + len(ids) * (TXT + S + PAD)
cv = Image.new("RGB", (W, H), (22, 22, 26)); d = ImageDraw.Draw(cv)
for j, (name, _) in enumerate(COLS):
    d.text((LAB + j * (S + PAD), 8), name if j == 0 else f"τ {name}", font=f1, fill=(255, 255, 255))
for r, sid in enumerate(ids):
    y = HDR + r * (TXT + S + PAD)
    d.text((6, y + TXT + S // 2 - 8), sid[-5:], font=f1, fill=(220, 220, 235))
    for j, (_, tag) in enumerate(COLS):
        x = LAB + j * (S + PAD)
        if tag is None:
            im = Image.open(f"{E}/src256/celeba/{sid}.png").convert("RGB")
        else:
            im = Image.open(f"{R}/out/main/{tag}/{sid}.png").convert("RGB")
            js = json.load(open(f"{R}/out/main/{tag}/{sid}.json"))
            d.text((x, y + 2), f"PSNR {js['PSNR']:.1f}  L∞ {js['Linf']:.0f}", font=f2, fill=(180, 190, 210))
        cv.paste(im, (x, y + TXT))
dst = f"{E}/results/grid/grid_confirm20_full.png"; cv.save(dst); print("->", dst, cv.size)
