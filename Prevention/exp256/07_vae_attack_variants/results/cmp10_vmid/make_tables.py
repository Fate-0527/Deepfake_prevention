# -*- coding: utf-8 -*-
"""[cmp10 사본: cmp7_t5_n20/make_tables.py + vmid 8칸 짧은 이름] [사본: runs/t200/make_t200_tables.py → 4방법 비교용] 방어 목록은 metrics.json 의 defs, 빈 칸(None)은 – 로, 평균은 한 모델이라도 비면 –. 표 1 은 PSNR·SSIM 만.
사용: python make_tables_cmp4.py <폴더(metrics.json 있는 곳)> <데이터셋 문구>
원본 설명: 테스트셋 test200 벤치마크 표 4종 (슬라이드 표 1~4 형식) — results/t200/metrics.json 에서 읽는다(재채점 없음).
  표 1  원본 vs 보호본 화질      : 행 = 방어, 열 = PSNR↑ SSIM↑ LPIPS↓ L2↓            (0줄)
  표 2  원본 합성 vs 보호본 합성  : 행 = 모델 + 계열 평균 + 전체 평균, 열 = 방어 × {PSNR↓, SSIM↓} (2줄)
  표 3  소스 vs 보호본 합성      : 같은 행, 열 = No defense + 방어 × {ISM↓, CIDR↑}           (1줄, IR-SE50)
  표 4  보호본 합성 얼굴 인식     : 행 = 모델 + Average, 열 = No defense + 방어 × {ArcFace↓, VGGFace↓} (3줄)
굵게 = 표 1 은 열마다, 나머지는 행마다 방어 중 최선(No defense 제외, 표시 자릿수로 반올림해 비교 → 동률 모두 굵게).
환경변수: T200_JSON(입력), T200_OUT(출력 폴더), T200_DS(데이터셋 문구) — 기본은 테스트셋 경로. 출력이 있으면 거부.
사용: /home/deepfake/miniforge3/envs/comfy/bin/python runs/t200/make_t200_tables.py
"""
import os, sys, json
E = "/data2/deepfake/exp256"
OUT = sys.argv[1]
JP = f"{OUT}/metrics.json"
DS = sys.argv[2]
J = json.load(open(JP)); A, Q = J["agg"], J["qual"]
NAMES = ["table1_quality", "table2_psnr_ssim", "table3_ism_cidr", "table4_arc_vgg"]
for n in NAMES:
    for ext in ("md", "png"):
        if os.path.exists(f"{OUT}/{n}.{ext}"): sys.exit(f"출력이 이미 있음(덮어쓰기 거부): {OUT}/{n}.{ext}")
os.makedirs(OUT, exist_ok=True)

MODELS = [("simswap", "SimSwap"), ("blendswap", "BlendSwap"), ("uniface", "UniFace"),
          ("instantid", "InstantID"), ("diffswap", "DiffSwap"), ("diffface", "DiffFace"),
          ("qwen2509", "Qwen 2509"), ("qwen2511", "Qwen 2511"), ("klein4b", "Klein 4B"), ("klein9b", "Klein 9B")]
FAM = [("GAN avg.", ["simswap", "blendswap", "uniface"]), ("Diffusion avg.", ["instantid", "diffswap", "diffface"]),
       ("DiT avg.", ["qwen2509", "qwen2511", "klein4b", "klein9b"])]
SHORT = {"fs12": "FaceShield (ε=12)", "cw8": "Bounded CW-8", "t5": "Orig. CW τ.35/.05", "fx010": "FLUX VAE τ0.10", "u005": "Ensemble ID τ0.05",
         "qmr": "Qwen·Mask·r50", "qmi": "Qwen·Mask·IRSE", "qnr": "Qwen·NoMask·r50", "qni": "Qwen·NoMask·IRSE",
         "fmr": "FLUX·Mask·r50", "fmi": "FLUX·Mask·IRSE", "fnr": "FLUX·NoMask·r50", "fni": "FLUX·NoMask·IRSE"}
DEF = [(g, SHORT.get(g, lab)) for g, lab in J["defs"]]
_ns = [A[m][g]["n"] for m, _ in MODELS for g, _ in [("clean", "")] + DEF if A[m].get(g)]
NMIN, NMAX = min(_ns), max(_ns)

def val(m, g, k):
    if g == "clean" and k in ("cidr", "psnr", "ssim"): return None
    return None if A[m].get(g) is None else A[m][g].get(k)
def mean(ms, g, k):
    v = [val(m, g, k) for m in ms]
    return None if any(x is None for x in v) else sum(v) / len(v)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Nimbus Roman", "DejaVu Serif"]

def grouped(name, groups, mets, fam=True):
    """groups = [(cond, label)], mets = [(key, header, prec, 'min'|'max')]."""
    rows = [(lab, {(g, k): val(m, g, k) for g, _ in groups for k, *_ in mets}) for m, lab in MODELS]
    if fam: rows += [(fl, {(g, k): mean(ms, g, k) for g, _ in groups for k, *_ in mets}) for fl, ms in FAM]
    rows.append(("Average", {(g, k): mean([m for m, _ in MODELS], g, k) for g, _ in groups for k, *_ in mets}))
    summ = {fl for fl, _ in FAM} | {"Average"}
    bold = {}
    for lab, d in rows:
        for k, _, p, b in mets:
            vs = [round(d[(g, k)], p) for g, _ in groups if g != "clean" and d[(g, k)] is not None]
            if not vs: continue
            best = (max if b == "max" else min)(vs)
            for g, _ in groups:
                bold[(lab, g, k)] = len(vs) > 1 and g != "clean" and d[(g, k)] is not None and round(d[(g, k)], p) == best
    fmt = lambda v, p: "–" if v is None else f"{v:.{p}f}"
    md = ["| Models |" + "".join(f" {gl} |" + " |" * (len(mets) - 1) for _, gl in groups),
          "|---|" + "---:|" * (len(mets) * len(groups)),
          "| |" + "".join("".join(f" {h} |" for _, h, _, _ in mets) for _ in groups)]
    for lab, d in rows:
        cells = []
        for g, _ in groups:
            for k, _, p, _ in mets:
                s = fmt(d[(g, k)], p); cells.append(f"**{s}**" if bold.get((lab, g, k)) else s)
        md.append(f"| {'**' + lab + '**' if lab in summ else lab} | " + " | ".join(cells) + " |")
    open(f"{OUT}/{name}.md", "w").write("\n".join(md) + "\n")
    FS, WM, WC, RH = 9.5, 1.15, 0.66, 0.235
    ncol = len(mets) * len(groups); W = WM + WC * ncol + 0.1; H = RH * (2 + len(rows) + 0.4) + 0.15
    fig = plt.figure(figsize=(W, H), dpi=220); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off"); x0 = 0.05
    xc = lambda j: x0 + WM + WC * (j + 0.5)
    hl = lambda yy, lw, xa=x0, xb=W - 0.05: ax.plot([xa, xb], [yy, yy], color="black", lw=lw, solid_capstyle="butt")
    y = 0.08; hl(y, 1.1); y += RH * 0.55
    ax.text(x0 + 0.04, y, "Models", ha="left", va="center", fontsize=FS)
    nm = len(mets)
    for j, (_, gl) in enumerate(groups):
        ax.text((xc(nm * j) + xc(nm * j + nm - 1)) / 2, y, gl, ha="center", va="center", fontsize=FS)
    y += RH * 0.5
    for j in range(len(groups)): hl(y, 0.5, x0 + WM + WC * nm * j + 0.06, x0 + WM + WC * (nm * j + nm) - 0.06)
    y += RH * 0.5
    for j in range(len(groups)):
        for i, (_, h, _, _) in enumerate(mets): ax.text(xc(nm * j + i), y, h, ha="center", va="center", fontsize=FS - 0.5)
    y += RH * 0.55; hl(y, 0.7); y += RH * 0.55
    first_sum = rows[len(MODELS)][0]
    for lab, d in rows:
        if lab == first_sum: y += RH * 0.05; hl(y - RH * 0.5, 0.6); y += RH * 0.25
        ax.text(x0 + 0.04, y, lab, ha="left", va="center", fontsize=FS)
        for j, (g, _) in enumerate(groups):
            for i, (k, _, p, _) in enumerate(mets):
                ax.text(xc(nm * j + i), y, fmt(d[(g, k)], p), ha="center", va="center", fontsize=FS,
                        fontweight="bold" if bold.get((lab, g, k)) else "normal", color="#555555" if g == "clean" else "black")
        y += RH
    hl(y - RH * 0.45, 1.1); fig.savefig(f"{OUT}/{name}.png", dpi=220, facecolor="white"); plt.close(fig)

# 표 1 — 행 = 방어 (슬라이드 1 순서)
T1 = [(g, l) for g, l in DEF if Q.get(g)]
M1 = [("psnr", "PSNR↑", 2, "max"), ("ssim", "SSIM↑", 4, "max")]
best1 = {k: (max if b == "max" else min)(round(Q[g][k], p) for g, _ in T1) for k, _, p, b in M1}
md = ["| 기법 | " + " | ".join(h for _, h, _, _ in M1) + " |", "|---|" + "---:|" * len(M1)]
for g, gl in T1:
    md.append(f"| {gl} | " + " | ".join((lambda s: f"**{s}**" if round(Q[g][k], p) == best1[k] else s)(f"{Q[g][k]:.{p}f}")
                                       for k, _, p, _ in M1) + " |")
open(f"{OUT}/table1_quality.md", "w").write("\n".join(md) + "\n")
fig = plt.figure(figsize=(5.0, 0.235 * (len(T1) + 1.6) + 0.15), dpi=220); ax = fig.add_axes([0, 0, 1, 1])
Wt, Ht = 5.0, 0.235 * (len(T1) + 1.6) + 0.15; ax.set_xlim(0, Wt); ax.set_ylim(Ht, 0); ax.axis("off")
hl = lambda yy, lw: ax.plot([0.05, Wt - 0.05], [yy, yy], color="black", lw=lw, solid_capstyle="butt")
y = 0.08; hl(y, 1.1); y += 0.235 * 0.55; xs = [2.6 + 1.3 * i for i in range(len(M1))]
ax.text(0.09, y, "Method", ha="left", va="center", fontsize=9.5)
for x, (_, h, _, _) in zip(xs, M1): ax.text(x, y, h, ha="center", va="center", fontsize=9.5)
y += 0.235 * 0.55; hl(y, 0.7); y += 0.235 * 0.55
for g, gl in T1:
    ax.text(0.09, y, gl, ha="left", va="center", fontsize=9.5)
    for x, (k, _, p, _) in zip(xs, M1):
        ax.text(x, y, f"{Q[g][k]:.{p}f}", ha="center", va="center", fontsize=9.5,
                fontweight="bold" if round(Q[g][k], p) == best1[k] else "normal")
    y += 0.235
hl(y - 0.235 * 0.45, 1.1); fig.savefig(f"{OUT}/table1_quality.png", dpi=220, facecolor="white"); plt.close(fig)

grouped("table2_psnr_ssim", [d for d in DEF if any(A[m].get(d[0]) for m, _ in MODELS)], [("psnr", "PSNR↓", 2, "min"), ("ssim", "SSIM↓", 3, "min")])
grouped("table3_ism_cidr", [("clean", "No defense")] + [d for d in DEF if any(A[m].get(d[0]) for m, _ in MODELS)], [("ism", "ISM↓", 3, "min"), ("cidr", "CIDR↑", 3, "max")])
grouped("table4_arc_vgg", [("clean", "No defense")] + [d for d in DEF if any(A[m].get(d[0]) for m, _ in MODELS)], [("arc", "ArcFace↓", 3, "min"), ("vgg", "VGGFace↓", 3, "min")], fam=False)
open(f"{OUT}/README.md", "w").write(
    f"# {DS} — 4방법 비교 표 (10모델, 모델별)\n\n입력 `{JP}` · 생성 `make_tables_cmp4.py`(t200 렌더러 사본)\n"
    f"칸별 n: 최소 {NMIN} · 최대 {NMAX}\n\n표 1 원본 vs 보호본 화질 / 표 2 원본 합성 vs 보호본 합성 / "
    f"표 3 소스 vs 보호본 합성(IR-SE50 ISM·CIDR) / 표 4 보호본 합성 얼굴 인식(ArcFace·VGG-Face)\n") if not os.path.exists(f"{OUT}/README.md") else None
print(f"-> {OUT}/table1~4 (.md/.png)  n {NMIN}~{NMAX}")
