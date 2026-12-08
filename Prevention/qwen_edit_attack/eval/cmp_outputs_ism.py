import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""Output comparison: clean headswap vs protected headswap, with ISM + face crops.

ISM = cos(ArcFace(x), ArcFace(clean source)).  Lower on the swap output = better protection
(the generated face no longer carries the protected person's identity).

Run: conda run -n instantid_faceswap python eval/cmp_outputs_ism.py
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from insightface.app import FaceAnalysis

ROOT = "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
OUT = "results/cmp_outputs_ism.png"

app = FaceAnalysis(name="antelopev2", root=ROOT,
                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))


def biggest_face(path):
    im = cv2.imread(path)
    faces = app.get(im)
    if not faces:
        return None, None
    f = sorted(faces, key=lambda x: (x["bbox"][2] - x["bbox"][0]) * (x["bbox"][3] - x["bbox"][1]))[-1]
    return f["embedding"], f["bbox"]


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def face_crop(path, bbox, pad=0.45):
    im = Image.open(path).convert("RGB")
    if bbox is None:
        return Image.new("RGB", (256, 256), "#ddd")
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(w, h) * (1 + pad)
    box = (max(0, cx - s / 2), max(0, cy - s / 2),
           min(im.size[0], cx + s / 2), min(im.size[1], cy + s / 2))
    return im.crop([int(v) for v in box])


# (title, path, subtitle)
PANELS = [
    ("① 원본 source",       "data/source.webp",                   "보호 대상 인물"),
    ("② 보호된 source",     "data/protected_source_vae_c500.png", "VAE untargeted C=500, D=0.914"),
    ("③ target (몸/장면)",  "data/target.jpg",                    "유지할 배경·구도"),
    ("④ clean swap",        "results/result_clean.png",           "공격 없음 → 성공적 딥페이크"),
    ("⑤ protected swap",    "results/result_protected_vae_c500.png", "보호 이미지 투입"),
]

emb_src, _ = biggest_face("data/source.webp")
if emb_src is None:
    raise SystemExit("no face in source")

cells = []
for title, path, sub in PANELS:
    e, bbox = biggest_face(path)
    ism = None if e is None else cos(e, emb_src)
    cells.append((title, sub, Image.open(path).convert("RGB"), face_crop(path, bbox), ism))

print("=== ISM vs 원본 source (glintr100) ===")
for title, _, _, _, ism in cells:
    print(f"{title:22s} ISM = {'n/a' if ism is None else f'{ism:.4f}'}")

# ---- render ----
CW_, PAD, TITLE_H, CROP, MID, CAP = 300, 16, 34, 220, 26, 92
ch = 396
W = len(cells) * CW_ + (len(cells) + 1) * PAD
H = 52 + TITLE_H + ch + MID + CROP + CAP
canvas = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(canvas)
F_H1 = ImageFont.truetype(FONT, 23, index=0)
F_T = ImageFont.truetype(FONT, 16, index=0)
F_C = ImageFont.truetype(FONT, 13, index=0)
F_I = ImageFont.truetype(FONT, 17, index=0)

d.text((PAD, 14), "보호 이미지 투입 결과 — ISM = 원본 인물과의 얼굴 유사도 (낮을수록 보호 성공)",
       font=F_H1, fill="black")
y_img, y_crop = 52 + TITLE_H, 52 + TITLE_H + ch + MID
y_cap = y_crop + CROP + 8

for i, (title, sub, img, crop, ism) in enumerate(cells):
    x = PAD + i * (CW_ + PAD)
    d.text((x, 52 + 6), title, font=F_T, fill="black")
    canvas.paste(img.resize((CW_, ch), Image.LANCZOS), (x, y_img))
    cw2 = min(CROP, int(CROP * crop.size[0] / crop.size[1]))
    canvas.paste(crop.resize((cw2, CROP), Image.LANCZOS), (x, y_crop))
    d.text((x, y_cap), sub, font=F_C, fill="#333")
    if ism is not None:
        col = "#0a7f35" if ism < 0.35 else ("#b00020" if ism > 0.55 else "#a86a00")
        d.text((x, y_cap + 22), f"ISM = {ism:.4f}", font=F_I, fill=col)

d.text((PAD, y_crop - 22), "↓ 얼굴 크롭 (자동 검출)", font=F_C, fill="#666")
canvas.save(OUT)
print(f"\nsaved {OUT}  ({W}x{H})")
