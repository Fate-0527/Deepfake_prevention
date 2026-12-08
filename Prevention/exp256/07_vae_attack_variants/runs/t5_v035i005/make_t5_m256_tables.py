# -*- coding: utf-8 -*-
"""T5 두 칸(original C&W τ 0.65/0.65 · 0.35/0.05)을 슬라이드 표 1~4 형식으로 — 같은 20장에서 비교군과 나란히.

  비교군 6종: 256 행렬 장별 원값(results/matrix256/<model>.csv, prot.csv)에서 T5 의 20장만 골라 다시 집계.
  Ours 두 칸: score_t5_m256.py(score_matrix256.py 사본, 경로만 다름)로 채점한 results/t5_v035i005_m256/*.csv.
  집계 공식은 score_matrix256.py report 와 같다(ISM = 장별 1−L 평균, CIDR = 장별 max(0, 1−Lc/Lp) 평균,
  2줄 = 장별 PSNR·SSIM 평균, 0줄 PSNR = 평균 MSE 로 계산, 3줄 = 검출된 장의 코사인 평균).
  CIDR·2줄의 clean 기준: 비교군 = 행렬 clean 합성, Ours = T5 자체 clean 합성(같은 실행 방식).

사용: /data2/cache/pipeline/envs/frscore/bin/python runs/t5_v035i005/make_t5_m256_tables.py
출력: results/t5_v035i005_m256/{tables.md, agg.json} — 이미 있으면 거부.
"""
import csv, json, math, os, sys
import numpy as np

E = "/data2/deepfake/exp256"
O = f"{E}/results/t5_v035i005_m256"
for f in ("tables.md", "agg.json"):
    if os.path.exists(f"{O}/{f}"): sys.exit(f"출력이 이미 있음(덮어쓰기 거부): {O}/{f}")

ids = [x.strip() for x in open(f"{E}/runs/t5_v035i005/ids_main.txt") if x.strip()]
assert len(ids) == 20 and len(set(ids)) == 20
FAMILY = {"GAN": ["simswap", "blendswap", "uniface"], "Diff": ["instantid", "diffswap", "diffface"],
          "DiT": ["qwen2511", "klein9b"]}
FAMLAB = {"GAN": "GAN avg.", "Diff": "Diffusion avg.", "DiT": "DiT avg."}
MODELS = [m for ms in FAMILY.values() for m in ms]
NAME = {"simswap": "SimSwap", "blendswap": "BlendSwap", "uniface": "UniFace", "instantid": "InstantID",
        "diffswap": "DiffSwap", "diffface": "DiffFace", "qwen2511": "Qwen 2511", "klein9b": "Klein 9B"}
BASE = [("init", "Initiative"), ("anti", "Anti-Forgery"), ("cmua", "CMUA"), ("dfrap", "DF-RAP"),
        ("fs8", "FaceShield (ε=8)"), ("fs12", "FaceShield (ε=12)")]
OURS = [("V065_I065", "Ours τ 0.65/0.65"), ("V035_I005", "Ours τ 0.35/0.05")]
DEF = BASE + OURS
SRCOF = {**{g: "mx" for g, _ in BASE}, **{g: "t5" for g, _ in OURS}}
fl = lambda x: float(x) if x not in ("", None) else float("nan")

# ── 장별 원값 ──────────────────────────────────────────────────────────────
S = {}
for m in MODELS:
    for r in csv.DictReader(open(f"{E}/results/matrix256/{m}.csv")):
        if r["id"] in ids: S[("mx", m, r["cond"], r["id"])] = r
    for r in csv.DictReader(open(f"{O}/{m}.csv")):
        S[("t5", m, r["cond"], r["id"])] = r

def agg(src, m, c):
    R = [S[(src, m, c, i)] for i in ids if (src, m, c, i) in S and S[(src, m, c, i)]["exists"] == "1"]
    assert len(R) == 20, (src, m, c, len(R))
    L = np.array([fl(r["irse_loss"]) for r in R])
    arc = np.array([fl(r["arc_sp"]) for r in R]); vgg = np.array([fl(r["vgg_sp"]) for r in R])
    d = {"n": len(R), "ism": float(np.mean(1 - L)),
         "arc": float(np.nanmean(arc)), "n_arc": int(np.sum(~np.isnan(arc))),
         "vgg": float(np.nanmean(vgg)), "n_vgg": int(np.sum(~np.isnan(vgg)))}
    if c != "clean":
        cid = []
        for r in R:
            org, adv = fl(S[(src, m, "clean", r["id"])]["irse_loss"]), fl(r["irse_loss"])
            cid.append(max(0, 1 - org / adv) if adv != 0 else 0)
        d["cidr"] = float(np.mean(cid))
        d["psnr"] = float(np.mean([fl(r["psnr_cc"]) for r in R]))
        d["ssim"] = float(np.mean([fl(r["ssim_cc"]) for r in R]))
    return d

A = {m: {"clean": agg("mx", m, "clean"), "clean_t5": agg("t5", m, "clean"),
         **{g: agg(SRCOF[g], m, g) for g, _ in DEF}} for m in MODELS}

Q = {}
for r in csv.DictReader(open(f"{E}/results/matrix256/prot.csv")):
    if r["id"] in ids and r["cond"] in dict(BASE): Q.setdefault(r["cond"], []).append(r)
for r in csv.DictReader(open(f"{O}/prot.csv")):
    Q.setdefault(r["cond"], []).append(r)
QUAL = {}
for g, _ in DEF:
    R = Q[g]; assert len(R) == 20 and {r["id"] for r in R} == set(ids), (g, len(R))
    lin = [fl(r["linf"]) for r in R]
    QUAL[g] = {"n": 20, "psnr": 10 * math.log10(1 / np.mean([fl(r["mse"]) for r in R])),
               "ssim": float(np.mean([fl(r["ssim"]) for r in R])), "lpips": float(np.mean([fl(r["lpips"]) for r in R])),
               "l2": float(np.mean([fl(r["l2"]) for r in R])), "linf_med": float(np.median(lin)), "linf_max": float(max(lin))}

# ── 점검: 같은 그림이면 같은 값 / T5 보고서와 대조 ──────────────────────────────
print("[점검] T5 clean == 행렬 clean 인 모델의 IR-SE50 loss 최대차:")
for m in ("uniface", "qwen2511", "klein9b"):
    print(f"   {m:9s} {max(abs(fl(S[('mx', m, 'clean', i)]['irse_loss']) - fl(S[('t5', m, 'clean', i)]['irse_loss'])) for i in ids):.2e}")
print("[대조] t5_v035i005.md 5·6절 (ISM clean/기준/후보 · CIDR 기준/후보 · ArcF clean→기준→후보):")
for m in MODELS:
    a = A[m]
    print(f"   {m:9s} ISM {a['clean_t5']['ism']:.3f}/{a['V065_I065']['ism']:.3f}/{a['V035_I005']['ism']:.3f}"
          f"  CIDR {a['V065_I065']['cidr']:.3f}/{a['V035_I005']['cidr']:.3f}"
          f"  ArcF {a['clean_t5']['arc']:.3f}→{a['V065_I065']['arc']:.3f}→{a['V035_I005']['arc']:.3f}"
          f"  2줄 PSNR {a['V065_I065']['psnr']:.1f}/{a['V035_I005']['psnr']:.1f}")
print(f"   0줄 PSNR {QUAL['V065_I065']['psnr']:.2f}/{QUAL['V035_I005']['psnr']:.2f}  LPIPS {QUAL['V065_I065']['lpips']:.4f}/{QUAL['V035_I005']['lpips']:.4f}")

# ── 표 ─────────────────────────────────────────────────────────────────────
def famval(key, g, ms): return float(np.mean([A[m][g][key] for m in ms]))
def rows_with_avg(key, groups, fam=True):
    R = [(NAME[m], {g: A[m][g][key] for g in groups}) for m in MODELS]
    if fam: R += [(f"**{FAMLAB[f]}**", {g: famval(key, g, ms) for g in groups}) for f, ms in FAMILY.items()]
    R.append(("**Average**", {g: famval(key, g, MODELS) for g in groups}))
    return R

def md_table(groups, mets, fam=True):
    """groups = [(cond, label)], mets = [(key, header, prec, better)] — 굵게 = 행마다 방어 중 최선(No defense 제외)."""
    gk = [g for g, _ in groups]
    L = ["| Models |" + "".join(f" {gl} |" + " |" * (len(mets) - 1) for _, gl in groups),
         "|---|" + "---:|" * (len(mets) * len(groups)),
         "| |" + "".join("".join(f" {h} |" for _, h, _, _ in mets) for _ in groups)]
    per = {k: rows_with_avg(k, [g for g in gk if not (g == "clean" and k in ("cidr", "psnr", "ssim"))], fam) for k, _, _, _ in mets}
    for ri in range(len(per[mets[0][0]])):
        lab = per[mets[0][0]][ri][0]; cells = []
        best = {}
        for k, _, p, better in mets:
            vals = {g: round(v, p) for g, v in per[k][ri][1].items() if g != "clean"}
            best[k] = (max if better == "max" else min)(vals.values())
        for g in gk:
            for k, _, p, _ in mets:
                v = per[k][ri][1].get(g)
                if v is None: cells.append("–"); continue
                s = f"{v:.{p}f}"
                cells.append(f"**{s}**" if (g != "clean" and round(v, p) == best[k]) else s)
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(L)

out = []
w = out.append
w("# T5 두 칸 × 비교군 — 같은 20장(confirm20) · 8모델 · 256")
w("")
w("Ours = original(무계) C&W, τ 만 다름(그 외 bsearch 10·800스텝·lr 0.003·r50 단독·EOT k4/0.25 동일). "
  "비교군 값은 256 행렬의 장별 원값에서 같은 20장만 골라 다시 집계했다(슬라이드의 200장 값과 다르다). "
  "Qwen 2509·Klein 4B 는 T5 에서 스왑하지 않아 빠졌다. 모든 칸 n=20.")
w("")
w("## 표 1. 원본 vs 보호본 화질 (PSNR, SSIM, LPIPS, L2)")
w("")
w("| 기법 | PSNR↑ | SSIM↑ | LPIPS↓ | L2↓ | L∞ 중앙 (최대) |")
w("|---|---:|---:|---:|---:|---:|")
qb = {"psnr": max(round(QUAL[g]["psnr"], 2) for g, _ in DEF), "ssim": max(round(QUAL[g]["ssim"], 4) for g, _ in DEF),
      "lpips": min(round(QUAL[g]["lpips"], 4) for g, _ in DEF), "l2": min(round(QUAL[g]["l2"], 3) for g, _ in DEF)}
for g, gl in [("dfrap", "DF-RAP"), ("fs8", "FaceShield ε8"), ("fs12", "FaceShield ε12"), ("init", "Initiative"),
              ("anti", "Anti-Forgery"), ("cmua", "CMUA")] + OURS:
    q = QUAL[g]; c = []
    for k, p in (("psnr", 2), ("ssim", 4), ("lpips", 4), ("l2", 3)):
        s = f"{q[k]:.{p}f}"; c.append(f"**{s}**" if round(q[k], p) == qb[k] else s)
    w(f"| {gl} | " + " | ".join(c) + f" | {q['linf_med']:.0f} ({q['linf_max']:.0f}) |")
w("")
w("## 표 2. 원본 합성 vs 보호본 합성 (PSNR, SSIM)")
w("")
w(md_table(DEF, [("psnr", "PSNR↓", 2, "min"), ("ssim", "SSIM↓", 3, "min")]))
w("")
w("## 표 3. 소스 vs 보호본 합성 (ISM, CIDR)")
w("")
w(md_table([("clean", "No defense")] + DEF, [("ism", "ISM↓", 3, "min"), ("cidr", "CIDR↑", 3, "max")]))
w("")
w("## 표 4. 보호본 합성 얼굴 인식 (ArcFace, VGGFace)")
w("")
w(md_table([("clean", "No defense")] + DEF, [("arc", "ArcFace↓", 3, "min"), ("vgg", "VGGFace↓", 3, "min")], fam=False))
w("")
w("주: No defense 는 행렬 clean 합성. Ours 의 CIDR·2줄은 T5 자체 clean 합성 기준이며, 이는 6모델에서 행렬 clean 과 같거나 "
  "평균 화소차 0.03/255 이하로 같고 DiffSwap·DiffFace 만 다르다(장마다 1쌍 실행). 그 둘의 T5 clean: " +
  "; ".join(f"{NAME[m]} ISM {A[m]['clean_t5']['ism']:.3f} · ArcF {A[m]['clean_t5']['arc']:.3f} · VGG {A[m]['clean_t5']['vgg']:.3f}"
            for m in ("diffswap", "diffface")) + ".")
nd = [(m, g, A[m][g]["n_arc"], A[m][g]["n_vgg"]) for m in MODELS for g in ["clean", "clean_t5"] + [g for g, _ in DEF]
      if A[m][g]["n_arc"] < 20 or A[m][g]["n_vgg"] < 20]
w("3줄 검출 실패로 빠진 장: " + ("없음" if not nd else ", ".join(f"{m}/{g} ArcF n={a} VGG n={v}" for m, g, a, v in nd)) + ".")
open(f"{O}/tables.md", "w").write("\n".join(out) + "\n")
json.dump({"ids": ids, "agg": A, "qual": QUAL}, open(f"{O}/agg.json", "w"), indent=1)
print(f"-> {O}/tables.md, agg.json")
