# -*- coding: utf-8 -*-
"""exp256 정본 육안 그리드 — 5열 고정.

열 순서는 사용자 확정(2026-11-12)이며 **변경 금지**:
    (1) 원본 소스   (2) 보호본 소스   (3) 타깃   (4) 원본 합성   (5) 보호본 합성

행은 --rows 로 고른다 (열 구성은 그대로):
    image : 행 = 평가 이미지   → 파일 grid5_<model>_<cond>.png
    cond  : 행 = 조건(칸)      → 파일 grid5_<model>__<id>.png
    model : 행 = 합성 모델     → 파일 grid5_<cond>__<id>.png

경로는 템플릿으로 해석한다. 자리표시자: {E} {R} {ds} {id} {cond} {model}
프리셋:
    main     : exp256 본 레이아웃 (src256/prot/swaps/<ds>/<cond>/<model>)
    runlocal : runs/<run>/{out/main/<cond>,swaps/<model>/<id>__<cond>}

사용 예:
  make_grid5.py --preset runlocal --run tau_id_070 \
      --ids runs/tau_id_070/ids_main.txt --rows cond \
      --models qwen2509,qwen2511,klein4b,klein9b \
      --conds V065_I065:0.65/0.65,V070_I070:0.70/0.70,V070_Im020:0.70/-0.20
"""
import argparse, csv, json, os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"

# ── 고정 열 정의 ───────────────────────────────────────────────────────────
COLS = ["(1) 원본 소스", "(2) 보호본 소스", "(3) 타깃", "(4) 원본 합성", "(5) 보호본 합성"]
# 각 열이 쓰는 템플릿 키. clean 합성은 swap 템플릿에 cond=CLEAN_COND 를 넣어 얻는다.
CLEAN_COND = "clean"

PRESETS = {
    "main": dict(
        src="{E}/src256/{ds}/{id}.png",
        prot="{E}/prot/{ds}/{cond}/{id}.png",
        swap="{E}/swaps/{ds}/{cond}/{model}/{id}.png",
        tgt_csv="{E}/csv/clean_{ds}.csv",
    ),
    "runlocal": dict(
        src="{E}/src256/{ds}/{id}.png",
        prot="{R}/out/main/{cond}/{id}.png",
        swap="{R}/swaps/{model}/{id}__{cond}.png",
        tgt_csv="{E}/csv/clean_{ds}.csv",
    ),
}

# ── 폰트 (한글) ────────────────────────────────────────────────────────────
def _font(sz):
    for p, idx in (("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
                   ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 0),
                   ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0)):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz, index=idx)
            except Exception:
                continue
    return ImageFont.load_default()

# ── 타일 ───────────────────────────────────────────────────────────────────
def tile(path, S, F):
    """없는 파일은 검은 사각형이 아니라 'MISSING' 로 표시해 조용한 누락을 막는다."""
    im = cv2.imread(path) if path and os.path.exists(path) else None
    if im is None:
        t = Image.new("RGB", (S, S), (48, 24, 24))
        d = ImageDraw.Draw(t)
        d.text((8, S // 2 - 10), "MISSING", font=F, fill=(255, 120, 120))
        d.text((8, S // 2 + 8), os.path.basename(path or "-")[:28], font=F, fill=(180, 110, 110))
        return t, False
    if im.shape[:2] != (S, S):
        ip = cv2.INTER_AREA if im.shape[0] > S else cv2.INTER_CUBIC
        im = cv2.resize(im, (S, S), interpolation=ip)
    return Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), True


def compose(rows, out, title, S=256):
    """rows = [(row_label, [p1..p5])]  — 열 5개 고정."""
    F1, F2, F3 = _font(18), _font(14), _font(12)
    PAD, LBL, HDR = 6, 28, 34
    nc, nr = len(COLS), len(rows)
    W = PAD + nc * (S + PAD)
    H = HDR + PAD + LBL + nr * (S + PAD + LBL)
    cv_ = Image.new("RGB", (W, H), (18, 18, 18))
    d = ImageDraw.Draw(cv_)
    d.text((PAD, 8), title, font=F1, fill=(255, 235, 120))
    y = HDR + PAD
    for i, h in enumerate(COLS):
        d.text((PAD + i * (S + PAD) + 3, y + 5), h, font=F2, fill=(170, 220, 255))
    y += LBL
    miss = 0
    for lab, paths in rows:
        assert len(paths) == nc, f"열 개수 불일치: {len(paths)} != {nc}"
        for i, p in enumerate(paths):
            t, ok = tile(p, S, F3)
            miss += (not ok)
            cv_.paste(t, (PAD + i * (S + PAD), y))
        d.text((PAD + 3, y + S + 4), lab, font=F2, fill=(215, 215, 215))
        y += S + PAD + LBL
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv_.save(out)
    print(f"{out}   ({nr}행 x 5열{'' if miss == 0 else f', 누락 {miss}'})")
    return miss


# ── 경로 해석 ──────────────────────────────────────────────────────────────
class Resolver:
    def __init__(self, a):
        pre = PRESETS[a.preset]
        self.R = a.run if (a.run and a.run.startswith("/")) else (f"{E}/runs/{a.run}" if a.run else "")
        self.ds = a.ds
        self.t = {k: (getattr(a, k) or pre[k]) for k in ("src", "prot", "swap")}
        self.tgt_csv = (a.tgt_csv or pre["tgt_csv"]).format(E=E, R=self.R, ds=self.ds)
        # 타깃: csv/clean_<ds>.csv 의 (pair_id -> target) 가 정답. 정렬 zip 금지.
        self.tgt = {}
        if os.path.exists(self.tgt_csv):
            for r in csv.DictReader(open(self.tgt_csv)):
                self.tgt[r["pair_id"]] = r["target"]
        else:
            sys.exit(f"[오류] 타깃 csv 없음: {self.tgt_csv}")
        self.prot_override = dict(kv.split("=", 1) for kv in (a.prot_override or []))
        self.swap_override = dict(kv.split("=", 1) for kv in (a.swap_override or []))

    def f(self, tpl, **kw):
        return tpl.format(E=E, R=self.R, ds=self.ds, **kw)

    def row(self, i, cond, model):
        prot_t = self.prot_override.get(cond, self.t["prot"])
        swap_t = self.swap_override.get(cond, self.t["swap"])
        return [
            self.f(self.t["src"], id=i, cond=cond, model=model),
            self.f(prot_t,        id=i, cond=cond, model=model),
            self.tgt.get(i, ""),
            self.f(swap_t, id=i, cond=CLEAN_COND, model=model),
            self.f(swap_t, id=i, cond=cond,       model=model),
        ]


def parse_conds(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, lab = part.partition(":")
        out.append((name, lab or name))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="runlocal", choices=list(PRESETS))
    p.add_argument("--run", default="", help="runs/ 아래 런 이름 또는 절대경로")
    p.add_argument("--ds", default="celeba")
    p.add_argument("--ids", required=True, help="파일 경로 또는 쉼표 목록")
    p.add_argument("--conds", required=True, help="cond[:라벨][,...]")
    p.add_argument("--models", required=True)
    p.add_argument("--rows", default="cond", choices=["image", "cond", "model"])
    p.add_argument("--out", default="", help="기본 <run>/grids 또는 CWD/grids")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--tag", default="")
    p.add_argument("--annot", default="", help="RESULT.json ('<model>|<cond>' -> {cidr,...}) 행 라벨에 CIDR 병기")
    p.add_argument("--src", default=""); p.add_argument("--prot", default="")
    p.add_argument("--swap", default=""); p.add_argument("--tgt_csv", default="")
    p.add_argument("--prot-override", action="append", default=[],
                   help="COND=템플릿 (칸 하나의 보호본이 다른 런에 있을 때)")
    p.add_argument("--swap-override", action="append", default=[],
                   help="COND=템플릿 (칸 하나의 합성이 다른 런에 있을 때). (4)원본합성도 같은 런에서 뽑는다.")
    a = p.parse_args()

    ids = ([l.strip() for l in open(a.ids) if l.strip()] if os.path.exists(a.ids)
           else [x.strip() for x in a.ids.split(",") if x.strip()])
    conds = parse_conds(a.conds)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    rs = Resolver(a)
    G = a.out or (f"{rs.R}/grids" if rs.R else "grids")
    ann = {}
    if a.annot and os.path.exists(a.annot):
        _j = json.load(open(a.annot))
        if isinstance(_j, dict) and "rows" in _j:          # score_*.py 형식
            ann = {f"{r['model']}|{r['cond']}": r for r in _j["rows"]}
        else:                                              # "<model>|<cond>" 평면 형식
            ann = {k: v for k, v in _j.items() if isinstance(v, dict)}
    sfx = f"_{a.tag}" if a.tag else ""

    def cidr(m, c):
        v = (ann.get(f"{m}|{c}") or {}).get("cidr")
        return "" if v is None else f"  CIDR {v:.3f}"

    total = 0
    if a.rows == "cond":
        for m in models:
            for i in ids:
                rows = [(f"{lab}{cidr(m, c)}", rs.row(i, c, m)) for c, lab in conds]
                total += compose(rows, f"{G}/grid5_{m}__{i}{sfx}.png",
                                 f"{m}  |  {i}  |  행 = 조건", a.size)
    elif a.rows == "image":
        for m in models:
            for c, lab in conds:
                rows = [(i, rs.row(i, c, m)) for i in ids]
                total += compose(rows, f"{G}/grid5_{m}_{c}{sfx}.png",
                                 f"{m}  |  {lab}{cidr(m, c)}  |  행 = 이미지", a.size)
    else:
        for c, lab in conds:
            for i in ids:
                rows = [(f"{m}{cidr(m, c)}", rs.row(i, c, m)) for m in models]
                total += compose(rows, f"{G}/grid5_{c}__{i}{sfx}.png",
                                 f"{lab}  |  {i}  |  행 = 모델", a.size)
    if total:
        print(f"\n[경고] 누락 타일 합계 {total} — 위 파일에서 MISSING 표시 확인", file=sys.stderr)


if __name__ == "__main__":
    main()
