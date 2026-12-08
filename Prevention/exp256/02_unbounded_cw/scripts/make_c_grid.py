# -*- coding: utf-8 -*-
"""c 축 육안 판정 그리드.

수치로는 "보이는가"를 못 가리므로 세 가지를 나란히 둔다:
  1행 보호본 전체     — 실제로 보게 되는 것
  2행 확대 크롭 ×3    — 노이즈가 가장 잘 보이는 창을 자동으로 고른다
  3행 차분 ×10        — 섭동의 공간 구조

확대 창은 중앙 고정이 아니라 "섭동은 많고 질감은 적은" 곳을 고른다.
사람 눈은 평탄한 면(이마·뺨) 위의 점 노이즈를 가장 잘 알아채므로,
판정은 그 최악 지점에서 해야 안전하다.

사용:
  python make_c_grid.py --sid img00017664 --src <원본디렉터리> \
      --out results/grid_c.png  LABEL=/경로/디렉터리 ...
"""
import os, sys, json, argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CROP, ZOOM, AMP = 96, 3, 10


def font(sz):
    for p in ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def local_std(g, k=9):
    """국소 표준편차 맵. 적분영상으로 박스 평균을 구한다."""
    p = np.pad(g, k // 2, mode="reflect")
    c1 = np.cumsum(np.cumsum(p, 0), 1)
    c2 = np.cumsum(np.cumsum(p * p, 0), 1)

    def box(c):
        return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)

    mu = box(np.pad(c1, ((1, 0), (1, 0))))
    m2 = box(np.pad(c2, ((1, 0), (1, 0))))
    return np.sqrt(np.clip(m2 - mu * mu, 0, None))


def pick_window(orig, pert, crop):
    """노이즈가 가장 잘 보이는 창 = 섭동이 충분히 실린 곳 중 가장 평탄한 곳.

    평탄함만 보면 흰 배경이 뽑힌다(질감 0, 섭동도 0). 섭동이 실제로 실린
    영역으로 먼저 걸러낸 뒤, 그 안에서 평탄한 창을 고른다.
    """
    g = orig.mean(2)
    tex = local_std(g)
    H, W = g.shape
    step = 8
    cand = []
    for y in range(0, H - crop + 1, step):
        for x in range(0, W - crop + 1, step):
            cand.append((y, x,
                         tex[y:y + crop, x:x + crop].mean(),
                         pert[y:y + crop, x:x + crop].mean()))
    pmax = max(c[3] for c in cand)
    # 섭동이 최대의 60% 이상 실린 창만 후보 — 얼굴 영역으로 한정된다
    keep = [c for c in cand if c[3] >= 0.6 * pmax] or cand
    # 그중에서도 피부 톤인 창만 — 머리카락(어둡고 질감 많음)과 날아간 배경을 뺀다
    bri = {(y, x): g[y:y + crop, x:x + crop].mean() for y, x, _, _ in keep}
    skin = [c for c in keep if 80 < bri[(c[0], c[1])] < 235] or keep
    y, x, t, p = min(skin, key=lambda c: c[2])      # 그중 가장 평탄한 곳
    return y, x, p / (t + 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid", required=True)
    ap.add_argument("--src", required=True, help="원본 PNG 디렉터리")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("cols", nargs="+", help="LABEL=디렉터리 꼴")
    a = ap.parse_args()

    orig = np.asarray(Image.open(f"{a.src}/{a.sid}.png").convert("RGB"), np.float32)
    H, W = orig.shape[:2]

    items = []
    for spec in a.cols:
        lab, d = spec.split("=", 1)
        p = f"{d}/{a.sid}.png"
        if not os.path.exists(p):
            print(f"  건너뜀 {lab}: {p} 없음")
            continue
        adv = np.asarray(Image.open(p).convert("RGB"), np.float32)
        jp = f"{d}/{a.sid}.json"
        st = json.load(open(jp)) if os.path.exists(jp) else None
        items.append((lab, adv, st))

    if not items:
        sys.exit("표시할 조건이 없다")

    # 확대 창: 모든 조건의 평균 섭동 기준으로 한 번만 고른다 (칸마다 같은 자리)
    pert = np.mean([np.abs(adv - orig).mean(2) for _, adv, _ in items], 0)
    y0, x0, score = pick_window(orig, pert, CROP)
    print(f"확대 창 (y={y0}, x={x0}) 크기 {CROP}  가시성 점수 {score:.3f}")

    S = CROP * ZOOM
    PAD, TOP = 12, 134
    cols = [("원본", orig, None)] + items
    Wt = len(cols) * (S + PAD) + PAD
    Ht = TOP + 3 * S + 3 * PAD + PAD
    cv = Image.new("RGB", (Wt, Ht), (22, 22, 26))
    dr = ImageDraw.Draw(cv)
    f1, f2 = font(21), font(14)

    if a.title:
        dr.text((PAD, 4), a.title, font=f2, fill=(150, 155, 170))

    for i, (lab, arr, st) in enumerate(cols):
        x = PAD + i * (S + PAD)
        d = np.abs(arr - orig)
        dr.text((x, 20), lab, font=f1, fill=(255, 255, 255))
        if st is None:
            info = "기준" if i == 0 else "(통계 없음)"
        else:
            v = st.get("viol", float("nan"))
            ok = "충족" if v <= 1e-6 else f"위반 {v:.3f}"
            # bounded 자산에는 c 가 없다 — 있을 때만 적는다
            head = f"c={st['c']:.1f}  {ok}" if st.get("c") is not None else ok
            info = (f"{head}\n"
                    f"s_id={st.get('s_id', float('nan')):+.3f}  "
                    f"s_vae={st.get('s_vae', float('nan')):.3f}\n"
                    f"L∞={st.get('Linf', float('nan')):.0f}  "
                    f"PSNR={st.get('PSNR', float('nan')):.1f}\n"
                    f"평균|d|={d.mean():.2f}  >8:{100 * (d > 8).mean():.2f}%")
        dr.text((x, 46), info, font=f2, fill=(170, 180, 200))

        full = Image.fromarray(arr.astype(np.uint8)).resize((S, S), Image.LANCZOS)
        crop = Image.fromarray(arr[y0:y0 + CROP, x0:x0 + CROP].astype(np.uint8)).resize(
            (S, S), Image.NEAREST)
        diff = Image.fromarray(np.clip(d[y0:y0 + CROP, x0:x0 + CROP] * AMP, 0, 255)
                               .astype(np.uint8)).resize((S, S), Image.NEAREST)
        cv.paste(full, (x, TOP))
        cv.paste(crop, (x, TOP + S + PAD))
        cv.paste(diff, (x, TOP + 2 * (S + PAD)))

    # 확대 창 위치를 원본 전체에 빨간 테두리로 표시
    sc = S / W
    dr.rectangle([PAD + x0 * sc, TOP + y0 * sc,
                  PAD + (x0 + CROP) * sc, TOP + (y0 + CROP) * sc],
                 outline=(255, 70, 70), width=2)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cv.save(a.out)
    print("->", a.out, cv.size)


if __name__ == "__main__":
    main()
