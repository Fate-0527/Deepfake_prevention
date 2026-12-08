# 원본 소스 vs 보호본(o800e8) — 확대 없이 256px 원본 크기. 윗줄 Source, 아랫줄 Protected.
import os, sys
from PIL import Image, ImageDraw, ImageFont
D = os.path.dirname(os.path.abspath(__file__)); PX = 256; LW = 150; GAP = 6
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
ids = sys.argv[1].split(",") if len(sys.argv) > 1 else ["img00000116", "img00000001", "img00000227", "img00000225"]
W = LW + len(ids) * PX + (len(ids) - 1) * GAP
im = Image.new("RGB", (W, 2 * PX + GAP), "white"); d = ImageDraw.Draw(im)
for r, (lab, suf) in enumerate([("Source", "source"), ("Protected\n(Ours)", "protected")]):
    d.multiline_text((10, r * (PX + GAP) + PX // 2 - 20), lab, fill="black", font=F)
    for j, pid in enumerate(ids):
        im.paste(Image.open(f"{D}/selected/{pid}_{suf}.png").convert("RGB").resize((PX, PX)),
                 (LW + j * (PX + GAP), r * (PX + GAP)))
out = f"{D}/figure_source_vs_protected.png"; im.save(out); print(out)
