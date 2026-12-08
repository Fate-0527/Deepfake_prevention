# -*- coding: utf-8 -*-
"""신원 인식 표(지표 3줄: 소스 ↔ 보호본 합성 코사인, ArcFace·VGG-Face) — 행 = 합성 모델, 열 = 방어 × {ArcFace, VGGFace}.
NullSwap 표 레이아웃(2단 헤더, 마지막에 Average 행). 값은 results/matrix256_metrics.json 에서 읽는다(재채점 없음).

사용: /home/deepfake/miniforge3/envs/comfy/bin/python tools/make_idrec_table.py
출력: results/matrix256_idrec.{png,tex,md} — 이미 있으면 거부한다(CHECKLIST D2).
굵게 = 행마다 인코더별로 방어 8종 중 최저값(No defense 제외).
"""
import os, sys, json
E = "/data2/deepfake/exp256"
J = json.load(open(f"{E}/results/matrix256_metrics.json"))
A = J["agg"]
OUT = f"{E}/results/matrix256_idrec"
for ext in ("png", "tex", "md"):
    if os.path.exists(f"{OUT}.{ext}"): sys.exit(f"출력이 이미 있음(덮어쓰기 거부): {OUT}.{ext}")

ROWS = [("simswap", "SimSwap"), ("blendswap", "BlendSwap"), ("uniface", "UniFace"),
        ("instantid", "InstantID"), ("diffswap", "DiffSwap"), ("diffface", "DiffFace"),
        ("qwen2509", "Qwen 2509"), ("qwen2511", "Qwen 2511"), ("klein4b", "Klein 4B"), ("klein9b", "Klein 9B")]
GROUPS = [("clean", "No defense"), ("init", "Initiative"), ("anti", "Anti-Forgery"), ("cmua", "CMUA"),
          ("dfrap", "DF-RAP"), ("fs8", "FaceShield (ε=8)"), ("fs12", "FaceShield (ε=12)"),
          ("o800e8", "Ours CW-8"), ("o800e12", "Ours CW-12")]
ENC = [("arc", "ArcFace↓"), ("vgg", "VGGFace↓")]
for m, _ in ROWS:
    for g, _ in GROUPS:
        n = A[m][g]["n"]; assert n in (199, 200), (m, g, n)

# 표 값: T[row_label][(g, enc)]
T = {}
for m, lab in ROWS:
    T[lab] = {(g, e): A[m][g][e] for g, _ in GROUPS for e, _ in ENC}
T["Average"] = {(g, e): sum(A[m][g][e] for m, _ in ROWS) / len(ROWS) for g, _ in GROUPS for e, _ in ENC}
LABELS = [lab for _, lab in ROWS] + ["Average"]
BOLD = {}
for lab in LABELS:
    for e, _ in ENC:
        best = min(T[lab][(g, e)] for g, _ in GROUPS if g != "clean")
        for g, _ in GROUPS:
            BOLD[(lab, g, e)] = g != "clean" and abs(T[lab][(g, e)] - best) < 1e-12
fmt = lambda v: f"{v:.3f}"

# ── Markdown (2단 헤더를 헤더행 + 첫 본문행으로 흉내) ────────────────────────────
md = ["| Models |" + "".join(f" {gl} | |" for _, gl in GROUPS),
      "|---|" + "---:|" * (2 * len(GROUPS)),
      "| |" + "".join(f" {ENC[0][1]} | {ENC[1][1]} |" for _ in GROUPS)]
for lab in LABELS:
    cells = []
    for g, _ in GROUPS:
        for e, _ in ENC:
            s = fmt(T[lab][(g, e)]); cells.append(f"**{s}**" if BOLD[(lab, g, e)] else s)
    name = f"**{lab}**" if lab == "Average" else lab
    md.append(f"| {name} | " + " | ".join(cells) + " |")
open(f"{OUT}.md", "w").write("\n".join(md) + "\n")

# ── LaTeX (booktabs) ───────────────────────────────────────────────────────
tex = [r"% 생성: tools/make_idrec_table.py ← results/matrix256_metrics.json",
       r"\begin{table*}[t]", r"\centering", r"\resizebox{\textwidth}{!}{%",
       r"\begin{tabular}{l" + "cc" * len(GROUPS) + "}", r"\toprule",
       "Models & " + " & ".join(r"\multicolumn{2}{c}{" + gl.replace("ε", r"$\epsilon$") + "}" for _, gl in GROUPS) + r" \\",
       "".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(GROUPS))),
       " & " + " & ".join(r"ArcFace$\downarrow$ & VGGFace$\downarrow$" for _ in GROUPS) + r" \\", r"\midrule"]
for lab in LABELS:
    if lab == "Average": tex.append(r"\midrule")
    cells = []
    for g, _ in GROUPS:
        for e, _ in ENC:
            s = fmt(T[lab][(g, e)]); cells.append(rf"\textbf{{{s}}}" if BOLD[(lab, g, e)] else s)
    tex.append(f"{lab} & " + " & ".join(cells) + r" \\")
tex += [r"\bottomrule", r"\end{tabular}}",
        r"\caption{Identity similarity between the source and the swap generated from the protected source "
        r"(cosine, lower is better). 256$\times$256, 200 CelebA-HQ pairs. Bold: lowest among defenses in each row.}",
        r"\label{tab:idrec}", r"\end{table*}"]
open(f"{OUT}.tex", "w").write("\n".join(tex) + "\n")

# ── PNG (booktabs 모양) ────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Nimbus Roman", "DejaVu Serif"]
FS = 9.5
WM, WC, RH = 1.05, 0.66, 0.235                     # 모델 열 폭, 숫자 열 폭, 행 높이 (인치)
ncol = 2 * len(GROUPS)
W = WM + WC * ncol + 0.1
nrow = 2 + len(LABELS) + 0.4
H = RH * nrow + 0.15
fig = plt.figure(figsize=(W, H), dpi=220)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
x0 = 0.05
xc = lambda j: x0 + WM + WC * (j + 0.5)           # 숫자 열 j 의 중심
y = 0.08
def hline(yy, lw, xa=x0, xb=W - 0.05): ax.plot([xa, xb], [yy, yy], color="black", lw=lw, solid_capstyle="butt")
hline(y, 1.1); y += RH * 0.55
ax.text(x0 + 0.04, y, "Models", ha="left", va="center", fontsize=FS)
for k, (_, gl) in enumerate(GROUPS):
    ax.text((xc(2 * k) + xc(2 * k + 1)) / 2, y, gl, ha="center", va="center", fontsize=FS)
y += RH * 0.5
for k in range(len(GROUPS)):
    hline(y, 0.5, x0 + WM + WC * 2 * k + 0.06, x0 + WM + WC * (2 * k + 2) - 0.06)
y += RH * 0.5
for k in range(len(GROUPS)):
    ax.text(xc(2 * k), y, ENC[0][1], ha="center", va="center", fontsize=FS - 0.5)
    ax.text(xc(2 * k + 1), y, ENC[1][1], ha="center", va="center", fontsize=FS - 0.5)
y += RH * 0.55; hline(y, 0.7); y += RH * 0.55
for lab in LABELS:
    if lab == "Average":
        y += RH * 0.05; hline(y - RH * 0.5, 0.6); y += RH * 0.25
    ax.text(x0 + 0.04, y, lab, ha="left", va="center", fontsize=FS)
    for k, (g, _) in enumerate(GROUPS):
        for i, (e, _) in enumerate(ENC):
            b = BOLD[(lab, g, e)]
            ax.text(xc(2 * k + i), y, fmt(T[lab][(g, e)]), ha="center", va="center", fontsize=FS,
                    fontweight="bold" if b else "normal", color="#555555" if g == "clean" else "black")
    y += RH
hline(y - RH * 0.45, 1.1)
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")
print(f"-> {OUT}.png / .tex / .md")
