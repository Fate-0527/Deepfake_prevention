# -*- coding: utf-8 -*-
"""방어 기법별 보호본·합성 결과 그리드.
사용: make_defense_grid.py <모델> [--ids 파일] [--tile 224] [--out 경로]

한 이미지당 두 줄:
  윗줄 = 보호본 소스 (첫 칸은 타깃)
  아랫줄 = 그 보호본으로 만든 합성 결과
열 = 타깃 | Clean(원본 소스) | DF-RAP | FaceShield e8 | FaceShield e12 | Initiative | Anti-Forgery | Ours
"""
import os, sys, csv
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
M = sys.argv[1]
IDS = sys.argv[sys.argv.index("--ids") + 1] if "--ids" in sys.argv else f"{E}/runs/confirm20/ids_main.txt"
S = int(sys.argv[sys.argv.index("--tile") + 1]) if "--tile" in sys.argv else 224
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else f"{E}/results/grid/defense_{M}.png"

def font(sz, bold=True):
    for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        try: return ImageFont.truetype(p, sz, index=1)
        except Exception: pass
    return ImageFont.load_default()
FH, FS, FT = font(26), font(19), font(17)

C20 = f"{E}/runs/confirm20"
# (표시이름, 보호본 경로패턴, 스왑 경로패턴)   None = 해당 칸 없음
COLS = [
    ("타깃",            None,                                  None),
    ("Clean (원본)",    E + "/src256/celeba/{i}.png",           E + "/swaps/celeba/clean/{m}/{i}.png"),
    ("DF-RAP",          E + "/prot/celeba/dfrap/{i}.png",       E + "/swaps/celeba/dfrap/{m}/{i}.png"),
    ("FaceShield e8",   E + "/prot/celeba/fs8/{i}.png",         E + "/swaps/celeba/fs8/{m}/{i}.png"),
    ("FaceShield e12",  E + "/prot/celeba/fs12/{i}.png",        E + "/swaps/celeba/fs12/{m}/{i}.png"),
    ("Initiative",      E + "/prot/celeba/init/{i}.png",        E + "/swaps/celeba/init/{m}/{i}.png"),
    ("Anti-Forgery",    E + "/prot/celeba/anti/{i}.png",        E + "/swaps/celeba/anti/{m}/{i}.png"),
    ("Ours τ.65/.65",   C20 + "/out/main/C_V065_I065/{i}.png",  C20 + "/swaps/{m}/C_V065_I065/{i}.png"),
]

ids = [l.strip() for l in open(IDS) if l.strip()]
pairs = {r["pair_id"]: r["target"] for r in csv.DictReader(open(f"{E}/csv/clean_celeba.csv"))}

PAD, LAB, HDR, RLAB = 6, 112, 108, 30     # 칸 간격 / 왼쪽 라벨 / 머리글 / 행 라벨
W = LAB + len(COLS) * (S + PAD)
H = HDR + len(ids) * (2 * (S + PAD) + RLAB + 14)
im = Image.new("RGB", (W, H), (22, 24, 28))
d = ImageDraw.Draw(im)

d.text((14, 16), f"방어 기법별 보호본과 합성 결과 — {M}, {len(ids)}장, 256px", font=FH, fill=(245, 245, 245))
d.text((14, 48), "윗줄 = 보호본 소스 · 아랫줄 = 그 보호본으로 만든 합성", font=FT, fill=(150, 160, 170))
for j, (name, _, _) in enumerate(COLS):
    x = LAB + j * (S + PAD)
    col = (235, 150, 90) if name.startswith("Ours") else (210, 215, 220)
    d.text((x + 4, HDR - 26), name, font=FS, fill=col)

def put(path, x, y):
    try:
        t = Image.open(path).convert("RGB")
        if t.size != (S, S): t = t.resize((S, S), Image.LANCZOS)
        im.paste(t, (x, y))
    except Exception:
        d.rectangle([x, y, x + S, y + S], fill=(45, 48, 54))
        d.text((x + 10, y + S // 2), "없음", font=FT, fill=(120, 125, 130))

y = HDR
for sid in ids:
    d.text((10, y + S // 2 - 10), sid.replace("img000", ""), font=FS, fill=(235, 238, 240))
    d.text((10, y + S + PAD + S // 2 - 10), "↓ 합성", font=FT, fill=(150, 160, 170))
    for j, (name, pp, sp) in enumerate(COLS):
        x = LAB + j * (S + PAD)
        if pp is None:                      # 타깃 열: 윗줄에만 타깃
            put(pairs[sid], x, y)
            d.rectangle([x, y + S + PAD, x + S, y + S + PAD + S], fill=(30, 33, 38))
        else:
            put(pp.format(i=sid), x, y)
            put(sp.format(m=M, i=sid), x, y + S + PAD)
    y += 2 * (S + PAD) + RLAB + 14
    d.line([(0, y - 20), (W, y - 20)], fill=(55, 60, 66), width=1)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
im.save(OUT)
print(f"-> {OUT}  ({im.size[0]}×{im.size[1]})")
