# -*- coding: utf-8 -*-
"""tau 2차원 격자를 한 장으로. 행=tau_vae, 열=tau_id.

G5/G6 는 축 하나씩만 보여 주므로 두 축의 상호작용이 안 보인다. 최적 tau 를 고르려면
두 축을 동시에 훑어야 하므로, 얼굴의 '노이즈가 가장 잘 보이는 창'만 떼어 행렬로 깐다.

  --mode zoom : 확대 크롭 (육안 판정용)
  --mode diff : 차분 x10  (섭동이 어디에 깔렸는지)
"""
import os, sys, json, argparse
import numpy as np
from PIL import Image, ImageDraw
from make_c_grid import font, pick_window, CROP, ZOOM, AMP

E = "/data2/deepfake/exp256"
TV = ["070", "085", "095", "105"]
TI = ["im012", "i000", "i015", "i028", "i040"]
TVL = {"070": "τ_vae 0.70", "085": "0.85", "095": "0.95", "105": "1.05 (끔)"}
TIL = {"im012": "τ_id −0.12", "i000": "0.00", "i015": "0.15",
       "i028": "0.28  ←판정선", "i040": "0.40"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="zoom", choices=["zoom", "diff"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sid = open(f"{E}/one/id_hard.txt").read().strip()
    orig = np.asarray(Image.open(f"{E}/pilot/src256/{sid}.png").convert("RGB"), np.float32)

    cells = {}
    for tv in TV:
        for ti in TI:
            p = f"{E}/one/a/v{tv}_{ti}/{sid}.png"
            if not os.path.exists(p):
                continue
            adv = np.asarray(Image.open(p).convert("RGB"), np.float32)
            jp = f"{E}/one/a/v{tv}_{ti}/{sid}.json"
            cells[(tv, ti)] = (adv, json.load(open(jp)) if os.path.exists(jp) else None)
    if not cells:
        sys.exit("셀이 없다")

    pert = np.mean([np.abs(v[0] - orig).mean(2) for v in cells.values()], 0)
    y0, x0, _ = pick_window(orig, pert, CROP)

    S = CROP * ZOOM
    LW, TH_, PAD, CAP = 150, 46, 10, 40     # 행라벨폭, 열라벨높이, 여백, 셀캡션
    W = LW + len(TI) * (S + PAD) + PAD
    H = TH_ + len(TV) * (S + CAP + PAD) + PAD
    cv = Image.new("RGB", (W, H), (22, 22, 26))
    dr = ImageDraw.Draw(cv)
    f1, f2, f3 = font(19), font(14), font(16)

    mode_desc = "확대 ×3 — 노이즈가 가장 잘 보이는 창" if a.mode == "zoom" else f"차분 ×{AMP}"
    dr.text((PAD, 6), f"tau 2차원 격자 ({mode_desc}) — {sid}, 800스텝, c 는 이진탐색, seed 1",
            font=f2, fill=(150, 155, 170))

    for j, ti in enumerate(TI):
        x = LW + j * (S + PAD)
        dr.text((x + 4, 24), TIL[ti], font=f3,
                fill=(255, 220, 120) if ti == "i028" else (255, 255, 255))

    for i, tv in enumerate(TV):
        y = TH_ + i * (S + CAP + PAD)
        dr.text((PAD, y + S // 2 - 10), TVL[tv], font=f1, fill=(255, 255, 255))
        for j, ti in enumerate(TI):
            x = LW + j * (S + PAD)
            if (tv, ti) not in cells:
                continue
            adv, st = cells[(tv, ti)]
            d = np.abs(adv - orig)
            if a.mode == "zoom":
                arr = adv[y0:y0 + CROP, x0:x0 + CROP]
            else:
                arr = np.clip(d[y0:y0 + CROP, x0:x0 + CROP] * AMP, 0, 255)
            cv.paste(Image.fromarray(arr.astype(np.uint8)).resize((S, S), Image.NEAREST), (x, y))
            if st:
                dr.text((x + 2, y + S + 3),
                        f"PSNR {st['PSNR']:.1f}   L∞ {st['Linf']:.0f}   c {st['c']:.1f}",
                        font=f2, fill=(170, 180, 200))
                sid_v = st["s_id"]
                dr.text((x + 2, y + S + 19),
                        f"s_id {sid_v:+.3f}" + ("  (판정선 미만)" if sid_v < 0.28 else "  (판정선 이상)"),
                        font=f2, fill=(130, 220, 140) if sid_v < 0.28 else (240, 140, 140))

    cv.save(a.out)
    print("->", a.out, cv.size, f" 창 (y={y0}, x={x0})")


if __name__ == "__main__":
    main()
