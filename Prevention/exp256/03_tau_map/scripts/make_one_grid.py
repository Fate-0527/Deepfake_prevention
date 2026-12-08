# -*- coding: utf-8 -*-
"""1장 심층 탐색 결과의 육안 판정 그리드.
수치(L2/PSNR)로는 "보이는가"를 못 가리므로 세 가지를 나란히 둔다:
  1행 보호본 전체        — 실제로 보게 되는 것
  2행 1:1 확대 크롭      — 얼굴 중앙 96px 를 3배로. 점 노이즈가 여기서 드러난다
  3행 차분 ×10           — 섭동의 공간 구조 (어디에 몰렸는지)
"""
import os, sys, json, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
sid = os.environ.get("ONE_SID") or open(f"{E}/one/id.txt").read().strip()
BASE = os.environ.get("ONE_BASE", f"{E}/one")
TAGS = sys.argv[1:] or ["L1_loose", "L2_cur", "L3_mid", "L4_tight", "L5_deep"]
CROP, ZOOM, AMP = 96, 3, 10

def font(sz):
    for p in ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz)
            except Exception: pass
    return ImageFont.load_default()

SRC = os.environ.get("ONE_SRC", f"{E}/pilot/src256")
orig = np.asarray(Image.open(f"{SRC}/{sid}.png").convert("RGB"), np.float32)
H, W = orig.shape[:2]
y0, x0 = (H - CROP) // 2, (W - CROP) // 2

cols = []
for t in ["ORIG"] + TAGS:
    if t == "ORIG":
        a = orig; lab = "원본"; st = None
    else:
        p = f"{BASE}/{t}/{sid}.png"
        if not os.path.exists(p): continue
        a = np.asarray(Image.open(p).convert("RGB"), np.float32)
        j = f"{BASE}/{t}/{sid}.json"
        st = json.load(open(j)) if os.path.exists(j) else None
        lab = t
    d = np.abs(a - orig)
    full = Image.fromarray(a.astype(np.uint8))
    crop = Image.fromarray(a[y0:y0+CROP, x0:x0+CROP].astype(np.uint8)).resize(
        (CROP*ZOOM, CROP*ZOOM), Image.NEAREST)
    diff = Image.fromarray(np.clip(d*AMP, 0, 255).astype(np.uint8)).resize(
        (CROP*ZOOM, CROP*ZOOM), Image.NEAREST)
    cols.append((lab, full, crop, diff, st, d))

CW_, PAD, TOP = CROP*ZOOM, 12, 112
rowh = [W, CW_, CW_]
Wtot = len(cols)*(CW_+PAD) + PAD
Htot = TOP + sum(rowh) + 3*PAD + PAD
canvas = Image.new("RGB", (Wtot, Htot), (22, 22, 26))
dr = ImageDraw.Draw(canvas)
f1, f2 = font(20), font(15)

for i, (lab, full, crop, diff, st, d) in enumerate(cols):
    x = PAD + i*(CW_+PAD)
    dr.text((x, 8), lab, font=f1, fill=(255, 255, 255))
    if st:
        info = (f"c={st['c']:.1f} r{st['round']}  L2={st['L2']:.2f}  Linf={st['Linf']:.0f}\n"
                f"s_vae={st['s_vae']:.3f}  s_id={st['s_id']:.3f}\n"
                f"평균|d|={d.mean():.2f}  >8:{100*(d>8).mean():.2f}%")
    else:
        info = "기준"
    dr.text((x, 34), info, font=f2, fill=(170, 180, 200))
    y = TOP
    canvas.paste(full.resize((CW_, CW_), Image.LANCZOS), (x, y)); y += rowh[0] and CW_
    y = TOP + CW_ + PAD
    canvas.paste(crop, (x, y)); y += CW_ + PAD
    canvas.paste(diff, (x, y))

for lbl, yy in (("전체", TOP), ("확대 ×3", TOP+CW_+PAD), (f"차분 ×{AMP}", TOP+2*(CW_+PAD))):
    dr.text((4, yy-2), "", font=f2, fill=(140, 140, 150))

out = os.environ.get("GRID_OUT", f"{E}/results/grid_one.png")
canvas.save(out)
print("->", out, canvas.size)
