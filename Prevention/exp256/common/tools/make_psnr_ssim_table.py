# -*- coding: utf-8 -*-
"""합성 교란 표 — 지표 2줄(clean 합성 ↔ 보호본 합성)의 PSNR↓ · SSIM↓ 를 한 표에 담는다.
레이아웃은 1줄 표(tools/make_cidr_ism_table.py)와 같다: 행 = 합성 모델 10 + 계열 평균(GAN·Diffusion·DiT) + 전체 평균,
열 = 방어 × {PSNR, SSIM}. No defense 는 clean ↔ clean 비교라 정의되지 않으므로 열에서 뺀다.
같은 수치를 행 = 방어로 놓은 두 번째 레이아웃은 tools/make_swapdist_table.py → results/matrix256_swapdist.*
값은 results/matrix256_metrics.json 에서 읽는다(재채점 없음). PSNR = 장별 PSNR 평균, SSIM = 장별 평균(score_all 표 B 관례).

사용: /home/deepfake/miniforge3/envs/comfy/bin/python tools/make_psnr_ssim_table.py
출력: results/matrix256_psnr_ssim.{png,tex,md} — 이미 있으면 거부한다(CHECKLIST D2).
굵게 = 행마다 방어 8종 중 최저(교란 최대). 표시 자릿수(PSNR 2, SSIM 3)로 반올림해 비교하므로 동률은 모두 굵게.
"""
import os, sys, json
E = "/data2/deepfake/exp256"
J = json.load(open(f"{E}/results/matrix256_metrics.json"))
A = J["agg"]
OUT = f"{E}/results/matrix256_psnr_ssim"
for ext in ("png", "tex", "md"):
    if os.path.exists(f"{OUT}.{ext}"): sys.exit(f"출력이 이미 있음(덮어쓰기 거부): {OUT}.{ext}")

MODELS = [("simswap", "SimSwap"), ("blendswap", "BlendSwap"), ("uniface", "UniFace"),
          ("instantid", "InstantID"), ("diffswap", "DiffSwap"), ("diffface", "DiffFace"),
          ("qwen2509", "Qwen 2509"), ("qwen2511", "Qwen 2511"), ("klein4b", "Klein 4B"), ("klein9b", "Klein 9B")]
FAMS = [("GAN avg.", "GAN"), ("Diffusion avg.", "Diff"), ("DiT avg.", "DiT")]   # (행 이름, JSON family 키)
GROUPS = [("init", "Initiative"), ("anti", "Anti-Forgery"), ("cmua", "CMUA"), ("dfrap", "DF-RAP"),
          ("fs8", "FaceShield (ε=8)"), ("fs12", "FaceShield (ε=12)"),
          ("o800e8", "Ours CW-8"), ("o800e12", "Ours CW-12")]
MET = [("psnr", "PSNR↓", 2), ("ssim", "SSIM↓", 3)]  # (키, 머리글, 표시 자릿수)

assert [m for m, _ in MODELS] == J["models"], J["models"]
for m, _ in MODELS:
    for g, _ in GROUPS:
        a = A[m][g]; assert a["n"] in (199, 200), (m, g, a["n"])
        for k, _, _ in MET: assert isinstance(a[k], float), (m, g, k, a[k])

mean = lambda ms, g, k: sum(A[m][g][k] for m in ms) / len(ms)
T = {lab: {(g, k): A[m][g][k] for g, _ in GROUPS for k, _, _ in MET} for m, lab in MODELS}
for lab, fk in FAMS:
    T[lab] = {(g, k): mean(J["family"][fk], g, k) for g, _ in GROUPS for k, _, _ in MET}
T["Average"] = {(g, k): mean([m for m, _ in MODELS], g, k) for g, _ in GROUPS for k, _, _ in MET}
LABELS = [lab for _, lab in MODELS] + [lab for lab, _ in FAMS] + ["Average"]
SUMMARY = {lab for lab, _ in FAMS} | {"Average"}

BOLD = {}
for lab in LABELS:
    for k, _, p in MET:
        best = min(round(T[lab][(g, k)], p) for g, _ in GROUPS)
        for g, _ in GROUPS:
            BOLD[(lab, g, k)] = round(T[lab][(g, k)], p) == best
fmt = lambda v, p: f"{v:.{p}f}"

# ── Markdown (2단 헤더를 헤더행 + 첫 본문행으로 흉내) ────────────────────────────
md = ["| Models |" + "".join(f" {gl} | |" for _, gl in GROUPS),
      "|---|" + "---:|" * (2 * len(GROUPS)),
      "| |" + "".join(f" {MET[0][1]} | {MET[1][1]} |" for _ in GROUPS)]
for lab in LABELS:
    cells = []
    for g, _ in GROUPS:
        for k, _, p in MET:
            s = fmt(T[lab][(g, k)], p); cells.append(f"**{s}**" if BOLD[(lab, g, k)] else s)
    name = f"**{lab}**" if lab in SUMMARY else lab
    md.append(f"| {name} | " + " | ".join(cells) + " |")
open(f"{OUT}.md", "w").write("\n".join(md) + "\n")

# ── LaTeX (booktabs) ───────────────────────────────────────────────────────
tex = [r"% 생성: tools/make_psnr_ssim_table.py ← results/matrix256_metrics.json",
       r"\begin{table*}[t]", r"\centering", r"\resizebox{\textwidth}{!}{%",
       r"\begin{tabular}{l" + "cc" * len(GROUPS) + "}", r"\toprule",
       "Models & " + " & ".join(r"\multicolumn{2}{c}{" + gl.replace("ε", r"$\epsilon$") + "}" for _, gl in GROUPS) + r" \\",
       "".join(rf"\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(len(GROUPS))),
       " & " + " & ".join(r"PSNR$\downarrow$ & SSIM$\downarrow$" for _ in GROUPS) + r" \\", r"\midrule"]
for lab in LABELS:
    if lab == FAMS[0][0]: tex.append(r"\midrule")
    cells = []
    for g, _ in GROUPS:
        for k, _, p in MET:
            s = fmt(T[lab][(g, k)], p); cells.append(rf"\textbf{{{s}}}" if BOLD[(lab, g, k)] else s)
    tex.append(f"{lab} & " + " & ".join(cells) + r" \\")
tex += [r"\bottomrule", r"\end{tabular}}",
        r"\caption{Disruption of the swap output: PSNR (dB) and SSIM between the clean swap and the swap generated "
        r"from the protected source (lower is stronger disruption). 256$\times$256, 200 CelebA-HQ pairs. "
        r"Family and overall averages are unweighted means over models. Bold: lowest among defenses in each row.}",
        r"\label{tab:psnr_ssim}", r"\end{table*}"]
open(f"{OUT}.tex", "w").write("\n".join(tex) + "\n")

# ── PNG (booktabs 모양, make_cidr_ism_table.py 와 같은 치수) ─────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Nimbus Roman", "DejaVu Serif"]
FS = 9.5
WM, WC, RH = 1.15, 0.66, 0.235                     # 모델 열 폭, 숫자 열 폭, 행 높이 (인치)
ncol = 2 * len(GROUPS)
W = WM + WC * ncol + 0.1
H = RH * (2 + len(LABELS) + 0.4) + 0.15
fig = plt.figure(figsize=(W, H), dpi=220)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
x0 = 0.05
xc = lambda j: x0 + WM + WC * (j + 0.5)           # 숫자 열 j 의 중심
def hline(yy, lw, xa=x0, xb=W - 0.05): ax.plot([xa, xb], [yy, yy], color="black", lw=lw, solid_capstyle="butt")
y = 0.08
hline(y, 1.1); y += RH * 0.55
ax.text(x0 + 0.04, y, "Models", ha="left", va="center", fontsize=FS)
for j, (_, gl) in enumerate(GROUPS):
    ax.text((xc(2 * j) + xc(2 * j + 1)) / 2, y, gl, ha="center", va="center", fontsize=FS)
y += RH * 0.5
for j in range(len(GROUPS)):
    hline(y, 0.5, x0 + WM + WC * 2 * j + 0.06, x0 + WM + WC * (2 * j + 2) - 0.06)
y += RH * 0.5
for j in range(len(GROUPS)):
    ax.text(xc(2 * j), y, MET[0][1], ha="center", va="center", fontsize=FS - 0.5)
    ax.text(xc(2 * j + 1), y, MET[1][1], ha="center", va="center", fontsize=FS - 0.5)
y += RH * 0.55; hline(y, 0.7); y += RH * 0.55
for lab in LABELS:
    if lab == FAMS[0][0]:
        y += RH * 0.05; hline(y - RH * 0.5, 0.6); y += RH * 0.25
    ax.text(x0 + 0.04, y, lab, ha="left", va="center", fontsize=FS)
    for j, (g, _) in enumerate(GROUPS):
        for i, (k, _, p) in enumerate(MET):
            ax.text(xc(2 * j + i), y, fmt(T[lab][(g, k)], p), ha="center", va="center", fontsize=FS,
                    fontweight="bold" if BOLD[(lab, g, k)] else "normal")
    y += RH
hline(y - RH * 0.45, 1.1)
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")
print(f"-> {OUT}.png / .tex / .md")
