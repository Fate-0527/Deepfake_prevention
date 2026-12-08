# -*- coding: utf-8 -*-
"""육안 확인용 비교 그리드.  사용: make_grid.py tau|defense

행 = 이미지, 열 = 조건. 각 조건은 [보호본 | 차분x10] 두 칸으로 낸다.
eps=8 섭동은 그냥 보면 미묘해서, 차분을 10배 증폭해 나란히 둬야 무엇이 다른지 보인다.
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def load_font(size=17):
    """한글이 보이는 폰트를 찾는다. 없으면 기본 폰트(한글 깨짐)."""
    for p in ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()

E = "/data2/deepfake/exp256"
mode = sys.argv[1] if len(sys.argv) > 1 else "tau"
AMP = 10
S = 256
PAD, LABEL = 6, 26

if mode == "step":
    SRC = f"{E}/pilot/src256"
    ids = [l.strip() for l in open(f"{E}/pilot/ids_pilot.txt")][:6]
    conds = [("T0", "T0 현행 200"), ("V3", "tau재조정 200"), ("G1", "400스텝"),
             ("G3", "800스텝"), ("G4", "1600스텝")]
    path = lambda c, i: f"{E}/tau/{c}/{i}.png"
    out = f"{E}/results/grid_step.png"
elif mode == "tau":
    SRC = f"{E}/pilot/src256"
    ids = [l.strip() for l in open(f"{E}/pilot/ids_pilot.txt")][:6]
    conds = [("T0", "T0 tau_v0.10 (현행)"), ("V1", "V1 0.58"),
             ("V2", "V2 0.66"), ("V3", "V3 0.71")]
    path = lambda c, i: f"{E}/tau/{c}/{i}.png"
    out = f"{E}/results/grid_tau.png"
else:
    SRC = f"{E}/src256/celeba"
    ids = [l.strip() for l in open(f"{E}/ids_celeba.txt")][:6]
    conds = [("ours8", "Ours e8"), ("fs8", "FaceShield e8"), ("init", "Initiative"),
             ("anti", "Anti-Forgery"), ("dfrap", "DF-RAP")]
    path = lambda c, i: f"{E}/prot/celeba/{c}/{i}.png"
    out = f"{E}/results/grid_defense.png"

cols = 1 + 2 * len(conds)
W = cols * (S + PAD) + PAD
H = LABEL + len(ids) * (S + PAD) + PAD
canvas = Image.new("RGB", (W, H), (24, 24, 28))
dr = ImageDraw.Draw(canvas)

heads = ["원본"] + [t for _, t in conds for t in (t, "diff x10")]
for k, h in enumerate(heads):
    dr.text((PAD + k * (S + PAD) + 4, 5), h, fill=(235, 235, 240), font=load_font())

for r, sid in enumerate(ids):
    y = LABEL + r * (S + PAD) + PAD
    sp = f"{SRC}/{sid}.png"
    if not os.path.exists(sp):
        continue
    a = np.asarray(Image.open(sp).convert("RGB"), np.float32)
    canvas.paste(Image.fromarray(a.astype(np.uint8)), (PAD, y))
    for k, (c, _) in enumerate(conds):
        p = path(c, sid)
        x = PAD + (1 + 2 * k) * (S + PAD)
        if not os.path.exists(p):
            dr.text((x + 8, y + 8), "없음", fill=(200, 90, 90))
            continue
        b = np.asarray(Image.open(p).convert("RGB"), np.float32)
        canvas.paste(Image.fromarray(b.astype(np.uint8)), (x, y))
        d = np.clip(np.abs(a - b) * AMP, 0, 255).astype(np.uint8)
        canvas.paste(Image.fromarray(d), (x + S + PAD, y))

os.makedirs(f"{E}/results", exist_ok=True)
canvas.save(out)
print(f"저장 {out}  ({canvas.size[0]}x{canvas.size[1]})")
