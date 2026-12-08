# -*- coding: utf-8 -*-
"""합성 교란 표(지표 2줄: clean 합성 ↔ 보호본 합성 PSNR·SSIM) — 행 = 방어, 열 = 합성 모델 × {PSNR, SSIM} + Average.
레이아웃은 'Model / Dataset / Method' 3단 헤더 + 계열(GAN·Diffusion·DiT) 헤더, 열별 1위 굵게·2위 밑줄.
값은 results/matrix256_metrics.json 에서 읽는다(재채점 없음). PSNR = 장별 PSNR 평균, SSIM = 장별 평균(score_all 표 B 관례).

사용: /home/deepfake/miniforge3/envs/comfy/bin/python tools/make_swapdist_table.py
출력: results/matrix256_swapdist.{png,tex,md} — 이미 있으면 거부한다(CHECKLIST D2).
"""
import os, sys, json
E = "/data2/deepfake/exp256"
J = json.load(open(f"{E}/results/matrix256_metrics.json"))
A = J["agg"]
OUT = f"{E}/results/matrix256_swapdist"
for ext in ("png", "tex", "md"):
    if os.path.exists(f"{OUT}.{ext}"): sys.exit(f"출력이 이미 있음(덮어쓰기 거부): {OUT}.{ext}")

FAMS = [("GAN", [("simswap", "SimSwap"), ("blendswap", "BlendSwap"), ("uniface", "UniFace")]),
        ("Diffusion", [("instantid", "InstantID"), ("diffswap", "DiffSwap"), ("diffface", "DiffFace")]),
        ("DiT", [("qwen2509", "Qwen 2509"), ("qwen2511", "Qwen 2511"), ("klein4b", "Klein 4B"), ("klein9b", "Klein 9B")])]
MODELS = [mm for _, ms in FAMS for mm in ms]
COLS = MODELS + [("avg", "Average")]
METH = [("init", "Initiative"), ("anti", "Anti-Forgery"), ("cmua", "CMUA"), ("dfrap", "DF-RAP"),
        ("fs8", "FaceShield (ε=8)"), ("fs12", "FaceShield (ε=12)")]
OURS = [("o800e8", "Ours CW-8"), ("o800e12", "Ours CW-12")]
ROWS = METH + OURS
MET = [("psnr", "PSNR↓", 2), ("ssim", "SSIM↓", 3)]
for m, _ in MODELS:
    for g, _ in ROWS:
        assert A[m][g]["n"] in (199, 200), (m, g, A[m][g]["n"])

def val(m, g, k):
    if m == "avg": return sum(A[mm][g][k] for mm, _ in MODELS) / len(MODELS)
    return A[m][g][k]
V = {(g, m, k): val(m, g, k) for g, _ in ROWS for m, _ in COLS for k, _, _ in MET}
RANK = {}                                           # 열마다 1위(굵게)·2위(밑줄) — 낮을수록 교란이 큼
for m, _ in COLS:
    for k, _, p in MET:
        order = sorted({round(V[(g, m, k)], p) for g, _ in ROWS})
        for g, _ in ROWS:
            r = round(V[(g, m, k)], p)
            RANK[(g, m, k)] = 1 if r == order[0] else (2 if len(order) > 1 and r == order[1] else 0)
fmt = lambda g, m, k, p: f"{V[(g, m, k)]:.{p}f}"
DS = "CelebA-HQ (256×256, 200 pairs)"

# ── Markdown ───────────────────────────────────────────────────────────────
md = ["| Model |" + "".join(f" {ml} | |" for _, ml in COLS),
      "|---|" + "---:|" * (2 * len(COLS)),
      f"| *Dataset* | *{DS}* |" + " |" * (2 * len(COLS) - 1),
      "| **Method** |" + "".join(f" {MET[0][1]} | {MET[1][1]} |" for _ in COLS)]
for g, gl in ROWS:
    cells = []
    for m, _ in COLS:
        for k, _, p in MET:
            s = fmt(g, m, k, p); r = RANK[(g, m, k)]
            cells.append(f"**{s}**" if r == 1 else (f"<u>{s}</u>" if r == 2 else s))
    md.append(f"| {'**' + gl + '**' if g in dict(OURS) else gl} | " + " | ".join(cells) + " |")
open(f"{OUT}.md", "w").write("\n".join(md) + "\n")

# ── LaTeX (booktabs) ───────────────────────────────────────────────────────
tx = lambda s: s.replace("ε", r"$\epsilon$").replace("↓", r"$\downarrow$").replace("×", r"$\times$")
spec = "l|" + "|".join("cc" for _ in COLS)
fam_hdr, c = [], 2
for fl, ms in FAMS:
    fam_hdr.append((rf"\multicolumn{{{2 * len(ms)}}}{{c|}}{{{fl}}}", c, c + 2 * len(ms) - 1)); c += 2 * len(ms)
tex = [r"% 생성: tools/make_swapdist_table.py ← results/matrix256_metrics.json",
       r"\begin{table*}[t]", r"\centering", r"\resizebox{\textwidth}{!}{%", rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
       " & " + " & ".join(h for h, _, _ in fam_hdr) + r" & \multicolumn{2}{c}{} \\",
       "".join(rf"\cmidrule(lr){{{a}-{b}}}" for _, a, b in fam_hdr),
       r"\textbf{Model} & " + " & ".join(rf"\multicolumn{{2}}{{c{'|' if i < len(COLS) - 1 else ''}}}{{{ml}}}"
                                        for i, (_, ml) in enumerate(COLS)) + r" \\", r"\midrule",
       rf"\textbf{{Dataset}} & \multicolumn{{{2 * len(COLS)}}}{{c}}{{{tx(DS)}}} \\", r"\midrule",
       r"\textbf{Method} & " + " & ".join(f"{tx(MET[0][1])} & {tx(MET[1][1])}" for _ in COLS) + r" \\", r"\midrule"]
for g, gl in ROWS:
    if g == OURS[0][0]: tex.append(r"\midrule")
    cells = []
    for m, _ in COLS:
        for k, _, p in MET:
            s = fmt(g, m, k, p); r = RANK[(g, m, k)]
            cells.append(rf"\textbf{{{s}}}" if r == 1 else (rf"\underline{{{s}}}" if r == 2 else s))
    name = rf"\textbf{{{tx(gl)}}}" if g in dict(OURS) else tx(gl)
    tex.append(f"{name} & " + " & ".join(cells) + r" \\")
tex += [r"\bottomrule", r"\end{tabular}}",
        r"\caption{Disruption of the swap output: clean swap vs.\ swap from the protected source "
        r"(lower PSNR/SSIM = stronger disruption). Bold: best, underline: second best in each column.}",
        r"\label{tab:swapdist}", r"\end{table*}"]
open(f"{OUT}.tex", "w").write("\n".join(tex) + "\n")

# ── PNG ────────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Nimbus Roman", "DejaVu Serif"]
FS = 9.5
WM, WC, RH = 1.25, 0.56, 0.235
ncol = 2 * len(COLS)
W = WM + WC * ncol + 0.12
H = RH * (4 + len(ROWS) + 0.6) + 0.2
fig = plt.figure(figsize=(W, H), dpi=220)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
x0 = 0.05; xL = x0 + WM; xR = xL + WC * ncol
xc = lambda j: xL + WC * (j + 0.5)
def hline(yy, lw, xa=x0, xb=xR): ax.plot([xa, xb], [yy, yy], color="black", lw=lw, solid_capstyle="butt")
def put(x, yy, s, ha="center", bold=False, italic=False, under=False, color="black", fs=FS):
    t = ax.text(x, yy, s, ha=ha, va="center", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal")
    if under: UNDER.append(t)
UNDER = []
y = 0.1; hline(y, 1.1); y += RH * 0.55
c = 0                                               # 계열 헤더
for fl, ms in FAMS:
    a, b = c, c + 2 * len(ms) - 1
    put((xc(a) + xc(b)) / 2, y, fl, italic=True)
    y2 = y + RH * 0.5; hline(y2, 0.5, xc(a) - WC / 2 + 0.06, xc(b) + WC / 2 - 0.06); c += 2 * len(ms)
y += RH
put(x0 + 0.04, y, "Model", ha="left", bold=True)
for i, (_, ml) in enumerate(COLS): put((xc(2 * i) + xc(2 * i + 1)) / 2, y, ml)
y_vtop = y - RH * 0.5
y += RH * 0.55; hline(y, 0.6); y_ds0 = y; y += RH * 0.5
put(x0 + 0.04, y, "Dataset", ha="left", bold=True); put((xL + xR) / 2, y, DS)
y += RH * 0.55; hline(y, 0.6); y_ds1 = y; y += RH * 0.5
put(x0 + 0.04, y, "Method", ha="left", bold=True)
for i in range(len(COLS)):
    put(xc(2 * i), y, MET[0][1], fs=FS - 0.5); put(xc(2 * i + 1), y, MET[1][1], fs=FS - 0.5)
y += RH * 0.55; hline(y, 0.7); y += RH * 0.5
for g, gl in ROWS:
    if g == OURS[0][0]:
        hline(y - RH * 0.45, 0.6); y += RH * 0.1
    put(x0 + 0.04, y, gl, ha="left", bold=g in dict(OURS))
    for i, (m, _) in enumerate(COLS):
        for j, (k, _, p) in enumerate(MET):
            r = RANK[(g, m, k)]
            put(xc(2 * i + j), y, fmt(g, m, k, p), bold=(r == 1), under=(r == 2))
    y += RH
y_bot = y - RH * 0.45
hline(y_bot, 1.1)
for i in range(len(COLS)):                          # 모델 사이 세로 구분선 (Model 행부터, Dataset 행은 건너뜀)
    xv = xL + WC * 2 * i
    for ya, yb in ((y_vtop, y_ds0), (y_ds1, y_bot)):
        ax.plot([xv, xv], [ya, yb], color="black", lw=0.4)
for ya, yb in ((y_vtop, y_ds0), (y_ds0, y_ds1), (y_ds1, y_bot)):   # 첫 열 오른쪽 선은 끊지 않는다
    ax.plot([xL, xL], [ya, yb], color="black", lw=0.4)
fig.canvas.draw()
inv = ax.transData.inverted()
for t in UNDER:                                     # 2위 밑줄
    bb = t.get_window_extent(); (xa, ya), (xb, yb) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    ax.plot([xa, xb], [max(ya, yb) + 0.012] * 2, color="black", lw=0.6)
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")
print(f"-> {OUT}.png / .tex / .md")
