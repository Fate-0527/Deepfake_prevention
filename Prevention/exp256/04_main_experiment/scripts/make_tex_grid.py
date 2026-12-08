# -*- coding: utf-8 -*-
"""texmask 육안 판정 그리드.
질문: 같은 제약(tau=0.70)에서 질감 마스킹이 가시성을 낮추는가.
수치(L2/Linf/>8%)는 전부 나빠졌으므로 판정은 눈으로만 한다.
tex_mask 가 작을수록 마스킹이 강하다 (0=없음, 0.10=2.2배, 0.02=5.8배 대비).
"""
import os, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
O = f"{E}/runs/texmask/out/main"
SRC = f"{E}/src256/celeba"
COLS = [("원본", None),
        ("VAE  마스킹 없음", f"{O}/VAE070_off"),
        ("VAE  tex=0.10",    f"{O}/VAE070_m010"),
        ("VAE  tex=0.02",    f"{O}/VAE070_m002"),
        ("ID  마스킹 없음",  f"{O}/ID070_off"),
        ("ID  tex=0.10",     f"{O}/ID070_m010"),
        ("ID  tex=0.02",     f"{O}/ID070_m002")]
SIDS = [l.strip() for l in open(f"{E}/runs/texmask/ids_main.txt") if l.strip()]
CROP, ZOOM, AMP = 96, 3, 10
CW = CROP * ZOOM

def font(sz):
    for p, i in (("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1),
                 ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0)):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz, index=i)
            except Exception: pass
    return ImageFont.load_default()

f1, f2, f3 = font(20), font(15), font(17)
LH, PAD, GUT, HDR, GAP, RLAB = 20, 12, 10, 44, 28, 170
TXT = 2 * LH + GUT
BLK = TXT + 3 * CW + 2 * PAD
Wtot = RLAB + len(COLS) * (CW + PAD) + PAD
Htot = HDR + len(SIDS) * BLK + (len(SIDS) - 1) * GAP + PAD
canvas = Image.new("RGB", (Wtot, Htot), (22, 22, 26))
dr = ImageDraw.Draw(canvas)

for i, (lab, d) in enumerate(COLS):
    col = (255, 255, 255) if d is None else ((160, 210, 255) if lab.startswith("VAE") else (255, 200, 150))
    dr.text((RLAB + i * (CW + PAD), 10), lab, font=f1, fill=col)
dr.text((8, 10), "tau=0.70", font=f1, fill=(255, 220, 140))

top = HDR
for sid in SIDS:
    orig = np.asarray(Image.open(f"{SRC}/{sid}.png").convert("RGB"), np.float32)
    H, W = orig.shape[:2]
    y0, x0 = (H - CROP) // 2, (W - CROP) // 2
    img_top = top + TXT
    dr.text((8, img_top + 6), sid, font=f3, fill=(235, 235, 245))
    for lbl, k in (("전체", 0), ("확대 x3", 1), (f"차분 x{AMP}", 2)):
        dr.text((8, img_top + k * (CW + PAD) + 32), lbl, font=f2, fill=(150, 152, 165))
    for i, (lab, d) in enumerate(COLS):
        x = RLAB + i * (CW + PAD)
        if d is None:
            a, st = orig, None
        else:
            p = f"{d}/{sid}.png"
            if not os.path.exists(p):
                dr.text((x, img_top + 8), "없음", font=f2, fill=(200, 90, 90)); continue
            a = np.asarray(Image.open(p).convert("RGB"), np.float32)
            jf = f"{d}/{sid}.json"
            st = json.load(open(jf)) if os.path.exists(jf) else None
        dd = np.abs(a - orig)
        if st:
            l1 = f"L2={st['L2']:.2f}  Linf={st['Linf']:.0f}"
            l2 = f"|d|={dd.mean():.2f}  >8:{100*(dd>8).mean():.2f}%"
        else:
            l1, l2 = "기준", ""
        dr.text((x, top), l1, font=f2, fill=(180, 190, 210))
        dr.text((x, top + LH), l2, font=f2, fill=(150, 160, 185))
        canvas.paste(Image.fromarray(a.astype(np.uint8)).resize((CW, CW), Image.LANCZOS), (x, img_top))
        canvas.paste(Image.fromarray(a[y0:y0+CROP, x0:x0+CROP].astype(np.uint8))
                     .resize((CW, CW), Image.NEAREST), (x, img_top + CW + PAD))
        canvas.paste(Image.fromarray(np.clip(dd*AMP, 0, 255).astype(np.uint8))
                     .resize((CW, CW), Image.NEAREST), (x, img_top + 2*(CW + PAD)))
    top += BLK + GAP

dst = f"{E}/results/grid/grid_texmask.png"
canvas.save(dst)
print("->", dst, canvas.size)
