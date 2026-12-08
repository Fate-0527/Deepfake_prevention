# -*- coding: utf-8 -*-
"""combo_grid 육안 판정 그리드. 5x5 (행=tau_vae, 열=tau_id) 를 이미지마다 한 블록으로 쌓는다.
보기 모드를 인자로 받아 파일을 따로 만든다: full | zoom | diff
사용: make_combo_grid.py zoom
"""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
OUT = f"{E}/runs/combo_grid/out/main"
SRC = f"{E}/src256/celeba"
CJ  = f"{E}/runs/combo_grid/swaps/klein9b/cidr_main.json"
MODE = (sys.argv[1] if len(sys.argv) > 1 else "zoom").lower()
assert MODE in ("full", "zoom", "diff")

TV = ["085", "080", "075", "070", "065"]      # 행: tau_vae
TI = ["085", "080", "075", "070", "065"]      # 열: tau_id
SIDS = [l.strip() for l in open(f"{E}/runs/combo_grid/ids_main.txt") if l.strip()]
CROP, ZOOM, AMP = 96, 3, 10
CW = CROP * ZOOM                              # 288

cid = {}
if os.path.exists(CJ):
    J = json.load(open(CJ))
    for enc in ("ArcFace", "IR-SE50"):
        if enc in J and "cells" in J[enc]:
            for t, v in J[enc]["cells"].items():
                cid.setdefault(t, {})[enc] = v["cidr"]

def font(sz):
    for p, i in (("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1),
                 ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", 1),
                 ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0)):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz, index=i)
            except Exception: pass
    return ImageFont.load_default()

f1, f2, f3 = font(24), font(15), font(19)
LH, PAD, GUT = 19, 12, 10
HDR  = 46                     # 맨 위 열 제목 띠
TXT  = 3 * LH + GUT           # 칸 글자 띠 (L2/Linf, |d|/>8%, CIDR)
ROW  = TXT + CW + PAD         # 한 행(tau_vae 하나)
BLK  = 34 + 5 * ROW           # 이미지 블록 = 제목 + 5행
GAP  = 34
RLAB = 230                    # 왼쪽 라벨 폭

NC = len(TI) + 1              # 원본 열 + 5
Wtot = RLAB + NC * (CW + PAD) + PAD
Htot = HDR + len(SIDS) * BLK + (len(SIDS) - 1) * GAP + PAD
canvas = Image.new("RGB", (Wtot, Htot), (22, 22, 26))
dr = ImageDraw.Draw(canvas)

VIEW = {"full": "전체", "zoom": f"확대 x{ZOOM}", "diff": f"차분 x{AMP}"}[MODE]
dr.text((8, 10), f"[{VIEW}]", font=f1, fill=(255, 220, 120))
dr.text((8, 10 + 26), "행=τ_vae 열=τ_id", font=f2, fill=(150, 152, 165))
for j, t in enumerate(["원본"] + [f"τ_id {t[0]}.{t[1:]}" for t in TI]):
    dr.text((RLAB + j * (CW + PAD), 12), t, font=f1, fill=(255, 255, 255))

def panel(a, orig):
    if MODE == "full":
        return Image.fromarray(a.astype(np.uint8)).resize((CW, CW), Image.LANCZOS)
    H, W = orig.shape[:2]
    y0, x0 = (H - CROP) // 2, (W - CROP) // 2
    if MODE == "zoom":
        return (Image.fromarray(a[y0:y0+CROP, x0:x0+CROP].astype(np.uint8))
                .resize((CW, CW), Image.NEAREST))
    d = np.clip(np.abs(a - orig) * AMP, 0, 255)
    return Image.fromarray(d.astype(np.uint8)).resize((CW, CW), Image.NEAREST)

top = HDR
for sid in SIDS:
    orig = np.asarray(Image.open(f"{SRC}/{sid}.png").convert("RGB"), np.float32)
    dr.text((8, top + 4), sid, font=f3, fill=(235, 235, 245))
    for i, tv in enumerate(TV):
        ry = top + 34 + i * ROW
        iy = ry + TXT
        dr.text((8, iy + CW // 2 - 14), f"τ_vae {tv[0]}.{tv[1:]}", font=f3, fill=(200, 205, 225))
        # 원본 열은 첫 행에만
        if i == 0:
            canvas.paste(panel(orig, orig), (RLAB, iy))
            dr.text((RLAB, ry), "기준", font=f2, fill=(180, 190, 210))
        for j, ti in enumerate(TI):
            tag = f"C_V{tv}_I{ti}"
            p, jf = f"{OUT}/{tag}/{sid}.png", f"{OUT}/{tag}/{sid}.json"
            if not os.path.exists(p): continue
            a = np.asarray(Image.open(p).convert("RGB"), np.float32)
            x = RLAB + (j + 1) * (CW + PAD)
            d = np.abs(a - orig)
            st = json.load(open(jf)) if os.path.exists(jf) else None
            if st:
                dr.text((x, ry), f"L2={st['L2']:.2f}  Linf={st['Linf']:.0f}",
                        font=f2, fill=(180, 190, 210))
            dr.text((x, ry + LH), f"|d|={d.mean():.2f}  >8:{100*(d>8).mean():.2f}%",
                    font=f2, fill=(150, 160, 185))
            c = cid.get(tag, {})
            if c:
                col = (120, 230, 150) if c.get("ArcFace", 0) >= 0.12 else (160, 170, 195)
                dr.text((x, ry + 2 * LH),
                        f"CIDR arc={c.get('ArcFace',0):.3f} irse={c.get('IR-SE50',0):.3f}",
                        font=f2, fill=col)
            canvas.paste(panel(a, orig), (x, iy))
    top += BLK + GAP

dst = f"{E}/results/grid/grid_combo_{MODE}.png"
canvas.save(dst)
print("->", dst, canvas.size)
