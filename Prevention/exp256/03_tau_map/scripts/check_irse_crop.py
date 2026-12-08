# -*- coding: utf-8 -*-
"""IR-SE50(논문 CIDR)의 고정 좌표 크롭이 우리 자산에서 얼굴을 제대로 잡는지 눈으로 확인한다.
논문 코드 전처리:  256 리사이즈 -> x[:, :, 35:223, 32:220] -> 112
검출기가 없으므로 정렬 규약이 다르면 얼굴이 어긋나게 잘린다."""
import os, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
Y0, Y1, X0, X1 = 35, 223, 32, 220          # id_loss.py 의 고정 크롭
ids = sorted(os.path.basename(p) for p in glob.glob(f"{E}/src256/celeba/*.png"))[:4]

ROWS = [("소스 원본",      lambda i: f"{E}/src256/celeba/{i}"),
        ("타깃",           lambda i: None),
        ("clean 합성본",   lambda i: f"{E}/swaps/celeba/clean/qwen2511/{i}"),
        ("보호 합성본",    lambda i: f"{E}/swaps/celeba/o200e8/qwen2511/{i}")]

def font(sz):
    for p in ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz)
            except Exception: pass
    return ImageFont.load_default()

rows = [r for r in ROWS if r[1](ids[0]) and os.path.exists(r[1](ids[0]))]
CELL, PAD, LEFT, TOP = 256, 10, 150, 40
W = LEFT + len(ids)*2*(CELL+PAD) + PAD
H = TOP + len(rows)*(CELL+PAD) + PAD
cv = Image.new("RGB", (W, H), (22,22,26)); dr = ImageDraw.Draw(cv)
f1, f2 = font(19), font(15)
dr.text((LEFT, 10), "왼쪽: 원본 256 + 크롭 영역 표시     오른쪽: 실제 입력 112 (3배 확대)", font=f2, fill=(180,190,210))

for ri,(lab, fn) in enumerate(rows):
    y = TOP + ri*(CELL+PAD)
    dr.text((8, y + CELL//2 - 10), lab, font=f1, fill=(255,255,255))
    for ci,i in enumerate(ids):
        p = fn(i)
        if not p or not os.path.exists(p): continue
        im = Image.open(p).convert("RGB")
        if im.size != (256,256): im = im.resize((256,256), Image.LANCZOS)
        box = im.copy(); d2 = ImageDraw.Draw(box)
        d2.rectangle([X0, Y0, X1-1, Y1-1], outline=(255,80,80), width=3)
        crop = im.crop((X0, Y0, X1, Y1)).resize((112,112), Image.LANCZOS).resize((CELL,CELL), Image.NEAREST)
        x = LEFT + ci*2*(CELL+PAD)
        cv.paste(box, (x, y)); cv.paste(crop, (x+CELL+PAD, y))

out = f"{E}/results/check_irse_crop.png"
cv.save(out); print("->", out, cv.size)
