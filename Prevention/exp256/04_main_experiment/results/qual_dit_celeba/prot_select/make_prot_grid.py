# 원본 vs 보호본(o800e8) 육안 확인: Source | Protected | Source 2x | Protected 2x | |delta|x10
import csv, sys, os, numpy as np
from PIL import Image, ImageDraw, ImageFont
E = "/data2/deepfake/exp256"; D = os.path.dirname(os.path.abspath(__file__)); PX = 256; HDR = 24
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
SRC = {r["pair_id"]: r["source"] for r in csv.DictReader(open(f"{E}/csv/clean_celeba.csv"))}
RK = {r["pair_id"]: r for r in csv.DictReader(open(f"{D}/invisibility_rank.csv"))}
ORDER = list(RK)
def zoom(im):  # 얼굴 중앙 128x128 → 256, nearest (노이즈를 뭉개지 않게)
    return im.crop((64, 64, 192, 192)).resize((PX, PX), Image.NEAREST)
def sheet(ids, name):
    cols = ["Source", "Protected (Ours)", "Source x2", "Protected x2", "|delta| x10"]
    im = Image.new("RGB", (len(cols) * PX, HDR + len(ids) * PX), "white"); d = ImageDraw.Draw(im)
    for j, t in enumerate(cols): d.text((j * PX + 4, 4), t, fill="black", font=F)
    for i, pid in enumerate(ids):
        a = Image.open(SRC[pid]).convert("RGB"); b = Image.open(f"{E}/prot/celeba/o800e8/{pid}.png").convert("RGB")
        dif = Image.fromarray(np.clip(np.abs(np.asarray(b, np.float32) - np.asarray(a, np.float32)) * 10, 0, 255).astype(np.uint8))
        for j, c in enumerate([a, b, zoom(a), zoom(b), dif]): im.paste(c.resize((PX, PX)) if j in (0, 1, 4) else c, (j * PX, HDR + i * PX))
        r = RK[pid]; tag = f"#{ORDER.index(pid)+1} {pid[-4:]}  LPIPS {float(r['lpips']):.4f}  PSNR {float(r['psnr']):.1f}"
        d.rectangle([0, HDR + i * PX, 300, HDR + i * PX + 18], fill="black"); d.text((3, HDR + i * PX + 1), tag, fill="yellow", font=F)
    im.save(f"{D}/{name}.png"); print(f"{D}/{name}.png")
if sys.argv[1] == "top":
    k = int(sys.argv[2]); sheet(ORDER[:k // 2], "grid_top01"); sheet(ORDER[k // 2:k], "grid_top02")
else:
    sheet(sys.argv[2].split(","), sys.argv[1])
