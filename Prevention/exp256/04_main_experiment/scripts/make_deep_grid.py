# -*- coding: utf-8 -*-
"""boundary_fine + term_isolation 을 이어 붙인 깊은 구간 육안 판정 그리드.
두 실험은 이미지 3장과 steps/lr/c_init/seed/EOT/r50_only 가 모두 같고
항 끄기도 가중치(w_vae / w_id = 0)로 되어 있어 한 축으로 이어 볼 수 있다.
사용: make_deep_grid.py VAE  또는  make_deep_grid.py ID
"""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
BF = f"{E}/runs/boundary_fine/out/main"
TI = f"{E}/runs/term_isolation/out/main"
SRC = f"{E}/src256/celeba"
AXIS = (sys.argv[1] if len(sys.argv) > 1 else "VAE").upper()

# (열 제목, 폴더) — 왼쪽이 얕고 오른쪽으로 갈수록 깊다
COLS = {
 "VAE": [("0.75", f"{BF}/VAE_075"), ("0.70", f"{TI}/VAE_070"), ("0.60", f"{TI}/VAE_060"),
         ("0.50", f"{TI}/VAE_050"), ("0.40", f"{TI}/VAE_040"), ("0.30", f"{TI}/VAE_030"),
         ("0.20", f"{TI}/VAE_020"), ("0.10", f"{TI}/VAE_010")],
 "ID":  [("0.75", f"{BF}/ID_075"),  ("0.70", f"{TI}/ID_p070"), ("0.50", f"{TI}/ID_p050"),
         ("0.30", f"{TI}/ID_p030"), ("0.10", f"{TI}/ID_p010"), ("-0.05", f"{TI}/ID_m005")],
}[AXIS]
SIDS = [l.strip() for l in open(f"{E}/runs/boundary_fine/ids_main.txt") if l.strip()]
CROP, ZOOM, AMP = 96, 3, 10
CW = CROP * ZOOM

def font(sz):
    for p, i in (("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1),
                 ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0)):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz, index=i)
            except Exception: pass
    return ImageFont.load_default()

f1, f2, f3 = font(22), font(15), font(17)
LH, PAD, GUT, HDR, GAP, RLAB = 20, 12, 10, 44, 28, 170
TXT = 2 * LH + GUT
BLK = TXT + 3 * CW + 2 * PAD

cells = [("원본", None)] + COLS
Wtot = RLAB + len(cells) * (CW + PAD) + PAD
Htot = HDR + len(SIDS) * BLK + (len(SIDS) - 1) * GAP + PAD
canvas = Image.new("RGB", (Wtot, Htot), (22, 22, 26))
dr = ImageDraw.Draw(canvas)

sym = "tau_vae" if AXIS == "VAE" else "tau_id"
for i, (lab, d) in enumerate(cells):
    x = RLAB + i * (CW + PAD)
    dr.text((x, 10), lab if d is None else f"{sym}={lab}", font=f1, fill=(255, 255, 255))
dr.text((8, 10), f"{AXIS} 단독", font=f1, fill=(255, 220, 140))

top = HDR
for sid in SIDS:
    orig = np.asarray(Image.open(f"{SRC}/{sid}.png").convert("RGB"), np.float32)
    H, W = orig.shape[:2]
    y0, x0 = (H - CROP) // 2, (W - CROP) // 2
    img_top = top + TXT
    dr.text((8, img_top + 6), sid, font=f3, fill=(235, 235, 245))
    for lbl, k in (("전체", 0), ("확대 x3", 1), (f"차분 x{AMP}", 2)):
        dr.text((8, img_top + k * (CW + PAD) + 32), lbl, font=f2, fill=(150, 152, 165))
    for i, (lab, d) in enumerate(cells):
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
        canvas.paste(Image.fromarray(a.astype(np.uint8)).resize((CW, CW), Image.LANCZOS),
                     (x, img_top))
        canvas.paste(Image.fromarray(a[y0:y0+CROP, x0:x0+CROP].astype(np.uint8))
                     .resize((CW, CW), Image.NEAREST), (x, img_top + CW + PAD))
        canvas.paste(Image.fromarray(np.clip(dd*AMP, 0, 255).astype(np.uint8))
                     .resize((CW, CW), Image.NEAREST), (x, img_top + 2*(CW + PAD)))
    top += BLK + GAP

dst = f"{E}/results/grid/grid_deep_{AXIS.lower()}.png"
canvas.save(dst)
print("->", dst, canvas.size)
