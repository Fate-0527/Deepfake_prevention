# 선정 2쌍(klein9b) 그림: Source | Protected(Ours) | |delta|x10 | Target | Clean | 비교군5 | Ours
import os, numpy as np
from PIL import Image, ImageDraw, ImageFont
D = os.path.dirname(os.path.abspath(__file__)); PX = 256; HDR = 26
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
COLS = ["Source", "Protected (Ours)", "|delta| x10", "Target", "Clean swap", "FaceShield e8",
        "FaceShield e12", "Initiative", "Anti-Forgery", "DF-RAP", "Ours"]
ids = ["img00000146", "img00000149"]
im = Image.new("RGB", (len(COLS) * PX, HDR + len(ids) * PX), "white"); d = ImageDraw.Draw(im)
for j, t in enumerate(COLS):
    d.text((j * PX + 4, 4), t, fill=(200, 0, 0) if t == "Ours" else "black", font=F)
for i, pid in enumerate(ids):
    fs = sorted(os.listdir(f"{D}/{pid}"))
    g = lambda pre: Image.open(f"{D}/{pid}/" + next(f for f in fs if f.startswith(pre))).convert("RGB")
    a, b = np.asarray(g("01"), np.float32), np.asarray(g("02"), np.float32)
    dif = Image.fromarray(np.clip(np.abs(b - a) * 10, 0, 255).astype(np.uint8))
    cells = [g("01"), g("02"), dif, g("03")] + [g(f"{k:02d}") for k in range(4, 11)]
    for j, c in enumerate(cells):
        im.paste(c.resize((PX, PX), Image.LANCZOS), (j * PX, HDR + i * PX))
    d.rectangle([0, HDR + i * PX, 112, HDR + i * PX + 19], fill="black")
    d.text((3, HDR + i * PX + 2), pid, fill="yellow", font=F)
x = (len(COLS) - 1) * PX; d.line([x, HDR, x, im.height], fill=(200, 0, 0), width=3)
im.save(f"{D}/figure_klein9b_0146_0149.png"); print(f"{D}/figure_klein9b_0146_0149.png")
