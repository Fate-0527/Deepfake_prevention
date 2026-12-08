# -*- coding: utf-8 -*-
"""정성 비교 열람용 그리드 (CelebA, DiT 스왑) — 지표 없이 육안 선별용.

행 = 한 쌍. 열 = Source | Target | Clean swap | 비교군 5종 swap | Ours(o800e8) swap.
페어링은 반드시 csv/clean_celeba.csv(역순 설계) 를 읽는다 — 정렬 zip 금지.

  python make_qual_browse.py swap <model> [per_page] [px]   # results/qual_dit_celeba/swap/<model>/
  python make_qual_browse.py prot [per_page] [px]           # results/qual_dit_celeba/prot/
  python make_qual_browse.py pick <model> <id,id,...> [px]  # results/qual_dit_celeba/pick_<model>.png
"""
import csv, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
OUT = f"{E}/results/qual_dit_celeba"
COLS = [("clean", "Clean"), ("fs8", "FaceShield e8"), ("fs12", "FaceShield e12"),
        ("init", "Initiative"), ("anti", "Anti-Forgery"), ("dfrap", "DF-RAP"),
        ("o800e8", "Ours")]
if os.environ.get("EXTRA"):  # 예: EXTRA=o200e8 → 마지막 열에 추가
    COLS.append((os.environ["EXTRA"], "Ours-" + os.environ["EXTRA"]))
ROWS = list(csv.DictReader(open(f"{E}/csv/clean_celeba.csv")))
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
except OSError:
    FONT = ImageFont.load_default()
HDR = 22


def load(p, px):
    return Image.open(p).convert("RGB").resize((px, px), Image.LANCZOS)


def sheet(cells, labels, px, row_tags):
    """cells: [[Image,...], ...] 행 단위. labels: 열 머리. row_tags: 행 왼쪽 위 표기."""
    nc = len(labels)
    W, H = nc * px, HDR + len(cells) * px
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    for j, t in enumerate(labels):
        d.text((j * px + 4, 3), t, fill=(200, 0, 0) if t == "Ours" else "black", font=FONT)
    for i, row in enumerate(cells):
        for j, c in enumerate(row):
            im.paste(c, (j * px, HDR + i * px))
        d.rectangle([0, HDR + i * px, 108, HDR + i * px + 17], fill="black")
        d.text((3, HDR + i * px + 1), row_tags[i], fill="yellow", font=FONT)
    # Ours 열 경계선
    x = (nc - 1) * px
    d.line([x, HDR, x, H], fill=(200, 0, 0), width=2)
    return im


def swap_row(r, model, px):
    pid = r["pair_id"]
    return [load(r["source"], px), load(r["target"], px)] + \
        [load(f"{E}/swaps/celeba/{c}/{model}/{pid}.png", px) for c, _ in COLS]


def cmd_swap(model, per, px):
    od = f"{OUT}/swap/{model}"; os.makedirs(od, exist_ok=True)
    labels = ["Source", "Target"] + [n for _, n in COLS]
    for k in range(0, len(ROWS), per):
        part = ROWS[k:k + per]
        im = sheet([swap_row(r, model, px) for r in part], labels, px,
                   [r["pair_id"] for r in part])
        fn = f"{od}/p{k // per:02d}_{part[0]['pair_id']}-{part[-1]['pair_id']}.png"
        im.save(fn); print(fn)


def cmd_prot(per, px):
    od = f"{OUT}/prot"; os.makedirs(od, exist_ok=True)
    labels = ["Source", "Ours protected", "|delta| x10"]
    for k in range(0, len(ROWS), per):
        part = ROWS[k:k + per]; cells = []
        for r in part:
            a = np.asarray(Image.open(r["source"]).convert("RGB"), np.float32)
            b = np.asarray(Image.open(f"{E}/prot/celeba/o800e8/{r['pair_id']}.png").convert("RGB"), np.float32)
            dif = Image.fromarray(np.clip(np.abs(b - a) * 10, 0, 255).astype(np.uint8))
            cells.append([load(r["source"], px),
                          load(f"{E}/prot/celeba/o800e8/{r['pair_id']}.png", px),
                          dif.resize((px, px), Image.NEAREST)])
        im = sheet(cells, labels, px, [r["pair_id"] for r in part])
        fn = f"{od}/p{k // per:02d}_{part[0]['pair_id']}-{part[-1]['pair_id']}.png"
        im.save(fn); print(fn)


def cmd_pick(model, ids, px, name=None):
    by = {r["pair_id"]: r for r in ROWS}
    labels = ["Source", "Target"] + [n for _, n in COLS]
    im = sheet([swap_row(by[i], model, px) for i in ids], labels, px, ids)
    fn = f"{OUT}/{name or 'pick_' + model}.png"; os.makedirs(os.path.dirname(fn), exist_ok=True)
    im.save(fn); print(fn)


def cmd_screen(model, px, per_row=5, rows_per=8):
    """전수 육안 선별용: (Clean | Ours) 묶음을 한 줄에 per_row 개. Clean-Ours LPIPS 내림차순."""
    order = [r["pair_id"] for r in csv.DictReader(open(f"{OUT}/review_order.csv"))
             if r["model"] == model]
    order.sort(key=lambda i: -float(next(x["lp_o800e8"] for x in csv.DictReader(
        open(f"{OUT}/review_order.csv")) if x["model"] == model and x["pair_id"] == i)))
    od = f"{OUT}/screen/{model}"; os.makedirs(od, exist_ok=True)
    per = per_row * rows_per
    for k in range(0, len(order), per):
        part = order[k:k + per]
        im = Image.new("RGB", (per_row * 2 * px + (per_row - 1) * 8, rows_per * px), "white")
        d = ImageDraw.Draw(im)
        for n, pid in enumerate(part):
            x0, y0 = (n % per_row) * (2 * px + 8), (n // per_row) * px
            im.paste(load(f"{E}/swaps/celeba/clean/{model}/{pid}.png", px), (x0, y0))
            im.paste(load(f"{E}/swaps/celeba/o800e8/{model}/{pid}.png", px), (x0 + px, y0))
            d.line([x0 + px, y0, x0 + px, y0 + px], fill=(200, 0, 0), width=2)
            d.rectangle([x0, y0, x0 + 40, y0 + 17], fill="black")
            d.text((x0 + 3, y0 + 1), pid[-4:], fill="yellow", font=FONT)
        fn = f"{od}/s{k // per:02d}.png"; im.save(fn); print(fn)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "screen":
        cmd_screen(a[1], int(a[2]) if len(a) > 2 else 160); sys.exit()
    if a[0] == "swap":
        cmd_swap(a[1], int(a[2]) if len(a) > 2 else 10, int(a[3]) if len(a) > 3 else 192)
    elif a[0] == "prot":
        cmd_prot(int(a[1]) if len(a) > 1 else 10, int(a[2]) if len(a) > 2 else 256)
    elif a[0] == "pick":
        cmd_pick(a[1], a[2].split(","), int(a[3]) if len(a) > 3 else 256, a[4] if len(a) > 4 else None)
