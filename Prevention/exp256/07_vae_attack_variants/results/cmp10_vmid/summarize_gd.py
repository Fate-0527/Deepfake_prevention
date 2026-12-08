# -*- coding: utf-8 -*-
"""[summarize_gd.py = summarize_vm.py 사본, 11-17 05:50 — 본실험 중간 보고용: GAN·Diff 6모델만(DiT 스왑 전). 모델 목록·제목·/6 만 바꿈]
cmp10 — vmid 8칸(VAE × 얼굴 마스크 × 신원 인코더) 요약: 칸별 FaceShield ε12 대비 승패 + 요인별 효과 + 얼굴 인식률(PSR 의 반대).
읽기만 한다(재채점 없음): build_metrics.py 의 metrics.json(fs12 + 8칸 전부) + 장별 CSV(인식률용).
  인식률 = 보호본 합성이 소스로 인식된 (모델, 장) 비율. cos(소스, 합성) ≥ 임계값이면 인식.
  임계값 = results/fr_threshold.json (IR-SE50·ArcFace(antelopev2) 의 EER / FAR1% / FAR0.1%) — 세 운용점 + clean 을 나란히(memory fr-threshold-calibration).
  승 = 모델별 CIDR(소수 셋째 자리 반올림)이 FaceShield ε12 보다 큼. 표 1 통과 = 보호본 PSNR·SSIM 모두 FaceShield ε12 이상.
사용: [VM_RUN=vmid256_p1] python summarize_vm.py <metrics.json> <출력 폴더>   → summary.md · summary_cells.png · summary_factors.png (있으면 거부)"""
import os, sys, csv, json, statistics as st
R = "/data2/deepfake/exp256/results"
VM = os.environ.get("VM_RUN", "vmid256_p1")
J = json.load(open(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
for n in ("summary.md", "summary_cells.png", "summary_factors.png"):
    if os.path.exists(f"{OUT}/{n}"): sys.exit(f"출력이 이미 있음(덮어쓰기 거부): {OUT}/{n}")
A, Q, ids = J["agg"], J["qual"], J["ids"]
MODELS = ["simswap", "blendswap", "uniface", "instantid", "diffswap", "diffface"]   # 중간 보고: DiT 4모델 제외
FAM = {"GAN": MODELS[:3], "Diff": MODELS[3:6], "DiT": MODELS[6:]}
CELLS = ["qmr", "qmi", "qnr", "qni", "fmr", "fmi", "fnr", "fni"]
COND = {g: g.upper() for g in CELLS}
LAB = {"fs12": "FaceShield ε12", "qmr": "Qwen·Mask·r50", "qmi": "Qwen·Mask·IRSE", "qnr": "Qwen·NoMask·r50", "qni": "Qwen·NoMask·IRSE",
       "fmr": "FLUX·Mask·r50", "fmi": "FLUX·Mask·IRSE", "fnr": "FLUX·NoMask·r50", "fni": "FLUX·NoMask·IRSE"}
present = [g for g in ["fs12"] + CELLS if Q.get(g)]
assert "fs12" in present, "fs12 가 metrics.json 에 없음"
TH = json.load(open(f"{R}/fr_threshold.json"))
OPS = [("EER", "EER"), ("FAR=1%", "FAR1%"), ("FAR=0.1%", "FAR0.1%")]

def rows(src, m):
    p = f"{R}/matrix256/{m}.csv" if src == "m256" else f"{R}/{VM}/swap_{m}.csv"
    try: return {(r["cond"], r["id"]): r for r in csv.DictReader(open(p))}
    except FileNotFoundError: return {}
D = {(src, m): rows(src, m) for src in ("m256", "vm") for m in MODELS}
def recog(g):
    """{(인코더, 운용점): 인식률} — 한 (모델, 장)이라도 없으면 None."""
    src, cond = ("m256", "fs12") if g == "fs12" else ("m256", "clean") if g == "clean_m256" else ("vm", "clean") if g == "clean" else ("vm", COND[g])
    vals = []
    for m in MODELS:
        for i in ids:
            r = D[(src, m)].get((cond, i))
            if r is None or r.get("irse_loss") in ("", None): return None
            vals.append((1 - float(r["irse_loss"]), float(r["arc_sp"]) if r["arc_sp"] not in ("", None) else float("nan")))
    out = {}
    for enc, k in (("IR-SE50", 0), ("ArcFace", 1)):
        for key, short in OPS:
            th = TH[enc][key]["th"]; v = [x[k] for x in vals if x[k] == x[k]]
            out[(enc, short)] = 100.0 * sum(x >= th for x in v) / len(v) if v else None
    return out
def cidr(g, m): return None if A[m].get(g) is None else A[m][g]["cidr"]
def mean(v): v = [x for x in v if x is not None]; return st.mean(v) if v else None

S = {}
for g in present:
    cs = [cidr(g, m) for m in MODELS]
    s = {"psnr": Q[g]["psnr"], "ssim": Q[g]["ssim"], "cidr": mean(cs) if all(c is not None for c in cs) else None,
         "fam": {f: mean([cidr(g, m) for m in ms]) for f, ms in FAM.items()}, "rec": recog(g)}
    if g != "fs12":
        s["wins"] = [m for m in MODELS if cidr(g, m) is not None and cidr("fs12", m) is not None and round(cidr(g, m), 3) > round(cidr("fs12", m), 3)]
        s["t1"] = s["psnr"] >= Q["fs12"]["psnr"] and s["ssim"] >= Q["fs12"]["ssim"]
    S[g] = s
rc_clean = recog("clean")
f2 = lambda v, p=3: "–" if v is None else f"{v:.{p}f}"
pc = lambda v: "–" if v is None else f"{v:.0f}%"
L = [f"# [중간 보고 — GAN·Diff 6모델만, DiT 4모델은 최종 보고에] vmid 8칸 요약 — FaceShield ε12 대비 (n = {len(ids)}장 × 6모델, 런 `{VM}`)", "",
     "승 = 모델별 CIDR 이 FaceShield ε12 보다 큼(소수 셋째 자리). 표 1 통과 = 보호본 PSNR·SSIM 모두 FaceShield 이상. "
     "인식률 = 보호본 합성이 소스로 인식된 (모델, 장) 비율 — 낮을수록 방어 성공.", "",
     "## 칸별", "",
     "| 칸 | 보호본 PSNR | SSIM | 표 1 | CIDR 평균 | GAN | Diff | DiT | FS12 대비 승(/6) | 이긴 모델 | IR-SE50 인식률 FAR0.1% | ArcFace 인식률 FAR0.1% |",
     "|---|---:|---:|:---:|---:|---:|---:|---:|---:|---|---:|---:|"]
for g in present:
    s = S[g]; r = s["rec"] or {}
    L.append(f"| {LAB[g]} | {s['psnr']:.2f} | {s['ssim']:.4f} | {'–' if g == 'fs12' else ('통과' if s['t1'] else '미달')} | {f2(s['cidr'])} | "
             f"{f2(s['fam']['GAN'])} | {f2(s['fam']['Diff'])} | {f2(s['fam']['DiT'])} | {'–' if g == 'fs12' else len(s['wins'])} | "
             f"{'–' if g == 'fs12' else ', '.join(s['wins']) or '없음'} | {pc(r.get(('IR-SE50', 'FAR0.1%')))} | {pc(r.get(('ArcFace', 'FAR0.1%')))} |")
L += ["", f"보호 없음(clean, 이 런의 원본 합성) 인식률: IR-SE50 FAR0.1% {pc((rc_clean or {}).get(('IR-SE50', 'FAR0.1%')))} · "
      f"ArcFace FAR0.1% {pc((rc_clean or {}).get(('ArcFace', 'FAR0.1%')))}", "",
      "## 얼굴 인식률 — 세 운용점 (IR-SE50 / ArcFace)", "",
      "| 칸 | " + " | ".join(f"{e} {o}" for e in ("IR-SE50", "ArcFace") for _, o in OPS) + " |", "|---|" + "---:|" * 6]
for g in ["clean"] + present:
    r = rc_clean if g == "clean" else S[g]["rec"]
    L.append(f"| {'보호 없음(clean)' if g == 'clean' else LAB[g]} | " + " | ".join(pc((r or {}).get((e, o))) for e in ("IR-SE50", "ArcFace") for _, o in OPS) + " |")

FACT = [("VAE", [("Qwen (τ_vae .35)", ["qmr", "qmi", "qnr", "qni"]), ("FLUX (τ_vae .10)", ["fmr", "fmi", "fnr", "fni"])]),
        ("얼굴 마스크", [("켬", ["qmr", "qmi", "fmr", "fmi"]), ("끔", ["qnr", "qni", "fnr", "fni"])]),
        ("신원 인코더", [("r50", ["qmr", "qnr", "fmr", "fnr"]), ("IRSE-101", ["qmi", "qni", "fmi", "fni"])])]
L += ["", "## 요인별 효과 (그 수준의 4칸 평균)", "",
      "| 요인 | 수준 | 칸 수 | 보호본 PSNR | SSIM | CIDR 평균 | GAN | Diff | DiT | FS12 대비 승(평균 /6) | IR-SE50 인식률 FAR0.1% |",
      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
FROWS = []
for fn, levels in FACT:
    for ln, gs in levels:
        gs = [g for g in gs if g in S]
        if not gs: continue
        v = {"psnr": mean([S[g]["psnr"] for g in gs]), "ssim": mean([S[g]["ssim"] for g in gs]), "cidr": mean([S[g]["cidr"] for g in gs]),
             "GAN": mean([S[g]["fam"]["GAN"] for g in gs]), "Diff": mean([S[g]["fam"]["Diff"] for g in gs]), "DiT": mean([S[g]["fam"]["DiT"] for g in gs]),
             "wins": mean([len(S[g]["wins"]) for g in gs]), "rec": mean([(S[g]["rec"] or {}).get(("IR-SE50", "FAR0.1%")) for g in gs])}
        FROWS.append((fn, ln, len(gs), v))
        L.append(f"| {fn} | {ln} | {len(gs)} | {f2(v['psnr'], 2)} | {f2(v['ssim'], 4)} | {f2(v['cidr'])} | {f2(v['GAN'])} | {f2(v['Diff'])} | {f2(v['DiT'])} | "
                 f"{f2(v['wins'], 1)} | {pc(v['rec'])} |")
fs = S["fs12"]
L += ["", f"FaceShield ε12 기준: 보호본 PSNR {fs['psnr']:.2f} · SSIM {fs['ssim']:.4f} · CIDR 평균 {f2(fs['cidr'])} "
      f"(GAN {f2(fs['fam']['GAN'])} · Diff {f2(fs['fam']['Diff'])} · DiT {f2(fs['fam']['DiT'])}) · IR-SE50 인식률 FAR0.1% {pc((fs['rec'] or {}).get(('IR-SE50', 'FAR0.1%')))}", ""]
open(f"{OUT}/summary.md", "w").write("\n".join(L) + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Nimbus Roman", "DejaVu Serif"]
def render(path, header, body, widths, bold_rows=()):
    W = sum(widths) + 0.2; H = 0.26 * (len(body) + 2) + 0.2
    fig = plt.figure(figsize=(W, H), dpi=220); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    hl = lambda yy, lw: ax.plot([0.1, W - 0.1], [yy, yy], color="black", lw=lw, solid_capstyle="butt")
    xs = [0.1 + sum(widths[:j]) for j in range(len(widths))]
    y = 0.1; hl(y, 1.1); y += 0.2
    for x, w, h in zip(xs, widths, header): ax.text(x + (0.04 if x == xs[0] else w / 2), y, h, ha="left" if x == xs[0] else "center", va="center", fontsize=9)
    y += 0.2; hl(y, 0.7); y += 0.2
    for k, row in enumerate(body):
        for x, w, c in zip(xs, widths, row):
            ax.text(x + (0.04 if x == xs[0] else w / 2), y, c, ha="left" if x == xs[0] else "center", va="center", fontsize=9,
                    fontweight="bold" if k in bold_rows else "normal")
        y += 0.26
    hl(y - 0.1, 1.1); fig.savefig(path, dpi=220, facecolor="white"); plt.close(fig)
render(f"{OUT}/summary_cells.png",
       ["Method", "PSNR", "SSIM", "Table 1", "CIDR avg", "GAN", "Diff", "DiT", "Wins vs FS12", "Recog. IRSE", "Recog. ArcF"],
       [[LAB[g].replace("FaceShield ε12", "FaceShield (ε=12)"), f"{S[g]['psnr']:.2f}", f"{S[g]['ssim']:.4f}",
         "–" if g == "fs12" else ("pass" if S[g]["t1"] else "fail"), f2(S[g]["cidr"]), f2(S[g]["fam"]["GAN"]), f2(S[g]["fam"]["Diff"]),
         f2(S[g]["fam"]["DiT"]), "–" if g == "fs12" else f"{len(S[g]['wins'])}/6",
         pc((S[g]["rec"] or {}).get(("IR-SE50", "FAR0.1%"))), pc((S[g]["rec"] or {}).get(("ArcFace", "FAR0.1%")))] for g in present],
       [1.7, 0.75, 0.8, 0.7, 0.8, 0.65, 0.65, 0.65, 1.0, 0.9, 0.9], bold_rows=(0,))
EN = {"VAE": "VAE", "얼굴 마스크": "Face mask", "신원 인코더": "ID encoder", "켬": "on", "끔": "off"}
render(f"{OUT}/summary_factors.png",
       ["Factor", "Level", "PSNR", "SSIM", "CIDR avg", "GAN", "Diff", "DiT", "Wins (avg/6)", "Recog. IRSE"],
       [[EN.get(fn, fn), EN.get(ln, ln).replace("τ_vae", "tau"), f2(v["psnr"], 2), f2(v["ssim"], 4), f2(v["cidr"]), f2(v["GAN"]), f2(v["Diff"]),
         f2(v["DiT"]), f2(v["wins"], 1), pc(v["rec"])] for fn, ln, _, v in FROWS],
       [0.95, 1.25, 0.75, 0.8, 0.8, 0.65, 0.65, 0.65, 1.0, 0.9])
print(f"-> {OUT}/summary.md · summary_cells.png · summary_factors.png")
