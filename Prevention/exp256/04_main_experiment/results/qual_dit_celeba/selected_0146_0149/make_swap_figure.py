# 본문용 합성 비교 그림(klein9b 2쌍): Source | Target | Clean | 비교군5 | Ours
# 보호본 비가시성은 별도 그림(prot_select/figure_source_vs_protected.png)이 맡으므로 여기선 뺀다.
import os
from PIL import Image, ImageDraw, ImageFont
D = os.path.dirname(os.path.abspath(__file__)); PX = 256; HDR = 26
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
COLS = [("01", "Source"), ("03", "Target"), ("04", "Clean"), ("05", "FaceShield e8"),
        ("06", "FaceShield e12"), ("07", "Initiative"), ("08", "Anti-Forgery"),
        ("09", "DF-RAP"), ("10", "Ours")]
ids = ["img00000146", "img00000149"]
im = Image.new("RGB", (len(COLS) * PX, HDR + len(ids) * PX), "white"); d = ImageDraw.Draw(im)
for j, (_, t) in enumerate(COLS):
    d.text((j * PX + 4, 4), t, fill=(200, 0, 0) if t == "Ours" else "black", font=F)
for i, pid in enumerate(ids):
    fs = sorted(os.listdir(f"{D}/{pid}"))
    for j, (pre, _) in enumerate(COLS):
        c = Image.open(f"{D}/{pid}/" + next(f for f in fs if f.startswith(pre))).convert("RGB")
        im.paste(c.resize((PX, PX), Image.LANCZOS), (j * PX, HDR + i * PX))
x = (len(COLS) - 1) * PX; d.line([x, HDR, x, im.height], fill=(200, 0, 0), width=3)
fn = f"{D}/figure_swap_klein9b_0146_0149.png"; im.save(fn); print(fn, im.size)
