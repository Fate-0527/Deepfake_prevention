# -*- coding: utf-8 -*-
"""boundary_fine 육안 판정 그리드.
한 축(VAE 또는 ID)의 tau 를 열로 두고, 이미지마다 3행을 쌓는다:
  전체 / 중앙 96px x3 확대 / 차분 x10
사용: make_bf_grid.py VAE  또는  make_bf_grid.py ID
"""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
OUT = f"{E}/runs/boundary_fine/out/main"
SRC = f"{E}/src256/celeba"
AXIS = (sys.argv[1] if len(sys.argv) > 1 else "VAE").upper()
TAUS = ["095", "090", "085", "080", "075"]
SIDS = [l.strip() for l in open(f"{E}/runs/boundary_fine/ids_main.txt") if l.strip()]
CROP, ZOOM, AMP = 96, 3, 10
CW = CROP * ZOOM

def font(sz):
    for p, i in (("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1),
                 ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", 1),
                 ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0)):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz, index=i)
            except Exception: pass
    return ImageFont.load_default()

f1, f2, f3 = font(22), font(15), font(17)
LH = 20                       # 한 줄 높이
PAD, GUT = 12, 10             # 칸 사이 / 글자-이미지 사이
HDR = 40                      # 맨 위 열 제목 띠
TXT = 2 * LH + GUT            # 칸마다 글자 띠 (두 줄)
BLK = TXT + 3 * CW + 2 * PAD  # 이미지 한 장이 차지하는 블록
GAP = 28                      # 블록 사이
RLAB = 170                    # 왼쪽 라벨 폭

cols = ["ORIG"] + [f"{AXIS}_{t}" for t in TAUS]
Wtot = RLAB + len(cols) * (CW + PAD) + PAD
Htot = HDR + len(SIDS) * BLK + (len(SIDS) - 1) * GAP + PAD
canvas = Image.new("RGB", (Wtot, Htot), (22, 22, 26))
dr = ImageDraw.Draw(canvas)

for i, tag in enumerate(cols):
    dr.text((RLAB + i * (CW + PAD), 8), "원본" if tag == "ORIG" else tag,
            font=f1, fill=(255, 255, 255))

top = HDR
for sid in SIDS:
    orig = np.asarray(Image.open(f"{SRC}/{sid}.png").convert("RGB"), np.float32)
    H, W = orig.shape[:2]
    y0, x0 = (H - CROP) // 2, (W - CROP) // 2
    img_top = top + TXT
    dr.text((8, img_top + 6), sid, font=f3, fill=(235, 235, 245))
    for lbl, k in (("전체", 0), ("확대 x3", 1), (f"차분 x{AMP}", 2)):
        dr.text((8, img_top + k * (CW + PAD) + 32), lbl, font=f2, fill=(150, 152, 165))
    for i, tag in enumerate(cols):
        x = RLAB + i * (CW + PAD)
        if tag == "ORIG":
            a, st = orig, None
        else:
            p = f"{OUT}/{tag}/{sid}.png"
            if not os.path.exists(p): continue
            a = np.asarray(Image.open(p).convert("RGB"), np.float32)
            jf = f"{OUT}/{tag}/{sid}.json"
            st = json.load(open(jf)) if os.path.exists(jf) else None
        d = np.abs(a - orig)
        if st:
            l1 = f"L2={st['L2']:.2f}  Linf={st['Linf']:.0f}"
            l2 = f"|d|={d.mean():.2f}  >8:{100*(d>8).mean():.2f}%"
        else:
            l1, l2 = "기준", ""
        dr.text((x, top), l1, font=f2, fill=(180, 190, 210))
        dr.text((x, top + LH), l2, font=f2, fill=(150, 160, 185))
        canvas.paste(Image.fromarray(a.astype(np.uint8)).resize((CW, CW), Image.LANCZOS),
                     (x, img_top))
        canvas.paste(Image.fromarray(a[y0:y0+CROP, x0:x0+CROP].astype(np.uint8))
                     .resize((CW, CW), Image.NEAREST), (x, img_top + CW + PAD))
        canvas.paste(Image.fromarray(np.clip(d*AMP, 0, 255).astype(np.uint8))
                     .resize((CW, CW), Image.NEAREST), (x, img_top + 2*(CW + PAD)))
    top += BLK + GAP

dst = f"{E}/results/grid/grid_bf_{AXIS.lower()}.png"
canvas.save(dst)
print("->", dst, canvas.size)
