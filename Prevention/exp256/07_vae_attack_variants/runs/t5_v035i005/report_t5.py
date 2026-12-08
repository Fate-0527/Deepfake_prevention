# -*- coding: utf-8 -*-
"""t5_v035i005 보고서 — score_t5.py 장별 CSV 와 공격 json 만 읽는다(모델 로드 없음).
사용: report_t5.py <out.md>
  같은 이름의 .json 과 runs/t5_v035i005/RESULT.json(그리드 --annot 용)도 만든다. 이미 있으면 거부한다.
순서(사용자 지시 11-12, memory report-visual-first): 육안(그리드) → 인식기 판정(PSR) → 0~3줄 지표.
지표 정의는 score_matrix256.py 와 같다(CIDR = 장별 max(0, 1−Lc/Lp) 평균, ISM = 장별 cos 평균, 0줄 PSNR 은 평균 MSE 로).
"""
import os, sys, csv, json, math, time
import numpy as np

E = "/data2/deepfake/exp256"; R = f"{E}/runs/t5_v035i005"
D = os.environ.get("T5_D", f"{E}/results/t5_v035i005")            # 시험용으로만 바꾼다(부분 데이터 확인)
OUT = sys.argv[1]; JS = OUT[:-3] + ".json"; ANN = os.environ.get("T5_ANN", f"{R}/RESULT.json")
for o in (OUT, JS, ANN):
    if os.path.exists(o): sys.exit(f"출력이 이미 있음(덮어쓰기 거부): {o}")
FAMILY = {"GAN": ["simswap", "blendswap", "uniface"], "Diff": ["instantid", "diffswap", "diffface"],
          "DiT": ["qwen2511", "klein9b"]}
MODELS = [m for f in FAMILY.values() for m in f]
CELLS = [("V065_I065", "0.65/0.65 (기준)"), ("V035_I005", "0.35/0.05 (후보)")]
COND_ALL = ["clean"] + [c for c, _ in CELLS]
ids = [l.strip() for l in open(f"{R}/ids_main.txt") if l.strip()]
THJ = json.load(open(f"{E}/results/fr_threshold.json"))
OPS = ["EER", "FAR=1%", "FAR=0.1%"]
TH = {enc: {op: THJ[key][op]["th"] for op in OPS} for enc, key in (("irse", "IR-SE50"), ("arc", "ArcFace"))}
# t 분포 0.975 분위수 (자유도 1..30)
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]

fl = lambda x: float(x) if x not in ("", None) else float("nan")
S = {}
for m in MODELS:
    if not os.path.exists(f"{D}/swap_{m}.csv"):
        print(f"[경고] {D}/swap_{m}.csv 없음 — 그 모델은 빈 칸으로 낸다", file=sys.stderr); continue
    for r in csv.DictReader(open(f"{D}/swap_{m}.csv")):
        if r["exists"] == "1": S[(m, r["cond"], r["id"])] = r
Q = {(r["cond"], r["id"]): r for r in csv.DictReader(open(f"{D}/prot.csv"))}
J = {(c, i): json.load(open(f"{R}/out/main/{c}/{i}.json")) for c, _ in CELLS for i in ids
     if os.path.exists(f"{R}/out/main/{c}/{i}.json")}

def ism(m, c, i):
    r = S.get((m, c, i)); return None if r is None else 1 - fl(r["irse_loss"])
def arc(m, c, i):
    r = S.get((m, c, i)); return None if r is None else fl(r["arc_sp"])
def cidr_i(m, c, i):
    a, b = S.get((m, "clean", i)), S.get((m, c, i))
    if a is None or b is None: return None
    lc, lp = fl(a["irse_loss"]), fl(b["irse_loss"])
    return max(0, 1 - lc / lp) if lp != 0 else 0
def mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return (float(np.mean(v)), len(v)) if v else (float("nan"), 0)
def ci(d):
    d = np.array([x for x in d if x is not None and not math.isnan(x)])
    n = len(d)
    if n < 2: return float("nan"), float("nan"), float("nan"), n
    h = T975[min(n - 1, 30) - 1] * d.std(ddof=1) / math.sqrt(n)
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h), n

L = []
def s(x=""): L.append(x)
res = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "ids": ids, "thresholds": TH, "models": MODELS, "family": FAMILY}

s("# T5 — τ 0.35/0.05 20장 확인 (confirm20 × 8모델) — 결과 보고")
s()
s(f"채점 {res['made']} · 계획 `results/PLAN_tau256_gan_diff.md` Task T5 · 실험 `runs/t5_v035i005` · "
  "사용자 지시(11-12) \"0.35, 0.05로 진행해서 지표랑 그리드 뽑아줘\"")
s()
s("설정: 무계 C&W, eps 8(초기화 반경) · EOT k4/min0.25 · steps 800 · bsearch 10 · lr 0.003 · r50_only · w 1/1 · "
  "seed 7730+1000·k(eot_ablate 와 같은 난수열). 기준 0.65/0.65 = eot_ablate B_k4m25 20장 사본.")
s("스왑: DiT 2종은 Blackwell(run_cidr_cells), GAN·Diff 6종은 장마다 1쌍 실행(tau_lo256 과 같은 방식) — clean·두 칸이 같은 조건.")
s()
s("| 줄 | 지표 | 비교 대상 |"); s("|---|---|---|")
s("| 0 | PSNR · SSIM · LPIPS · L2 | 소스 vs 보호본 |"); s("| 1 | ISM · CIDR (IR-SE50) | 소스 ↔ 보호본 합성 |")
s("| 2 | PSNR · SSIM | clean 합성 ↔ 보호본 합성 |"); s("| 3 | ArcFace · VGG-Face 코사인 | 소스 ↔ 보호본 합성 |")
s()

# ── 1. 실행 상태 ───────────────────────────────────────────────────────────
s("## 1. 실행 상태")
s()
for c, lab in CELLS:
    js = [J[(c, i)] for i in ids if (c, i) in J]
    nv = sum(j["viol"] > 1e-6 for j in js)
    s(f"- 보호본 {lab}: {len(js)}/20장, viol>0 {nv}장")
cnt = {m: {c: sum((m, c, i) in S for i in ids) for c in COND_ALL + (["clean_r2"] if m == "diffface" else [])} for m in MODELS}
s("- 스왑 출력(장): " + " · ".join(f"{m} " + "/".join(str(v) for v in cnt[m].values()) for m in MODELS)
  + "  (clean/기준/후보[/clean_r2])")
res["counts"] = cnt
js = [J[("V035_I005", i)] for i in ids if ("V035_I005", i) in J]
if js:
    sv = [j["s_vae"] for j in js]; si = [j["s_id"] for j in js]; cc = [j["c"] for j in js]; rr = [j.get("rounds_run") for j in js]
    s(f"- 후보 칸 착지값(20장): s_vae {min(sv):.3f}~{max(sv):.3f} · s_id {min(si):.3f}~{max(si):.3f} · "
      f"c 중앙 {np.median(cc):.0f} ({min(cc):.0f}~{max(cc):.0f}) · rounds_run {min(rr)}~{max(rr)}")
s()

# ── 2. 육안 ────────────────────────────────────────────────────────────────
s("## 2. 육안 판정 (1순위) — 그리드 `runs/t5_v035i005/grids/`")
s()
s("5열 고정 포맷(원본 소스 / 보호본 소스 / 타깃 / 원본 합성 / 보호본 합성), `tools/make_grid5.py`.")
s()
s("- 모델별 20장: `grid5_<모델>_V035_I005.png` (후보), `grid5_<모델>_V065_I065.png` (기준)")
s("- 장별 8모델: `grid5_V035_I005__<장>.png`")
s()
s("**사용자 판정 (모델별: 보호본 합성이 원본 합성과 눈에 다른 장 수 / 20)**")
s()
s("| 모델 | 0.65/0.65 | 0.35/0.05 |"); s("|---|---|---|")
for m in MODELS: s(f"| {m} |   |   |")
s()

# ── 3. PSR ─────────────────────────────────────────────────────────────────
s("## 3. 인식기 판정 — PSR (보호본 합성이 소스로 인식되지 않은 장의 비율)")
s()
s("임계값은 `results/fr_threshold.json`(CelebA-HQ 신원으로 직접 유도). 보호 성공 = cos(소스, 합성) < 임계. "
  "**clean 열은 보호 전 기준률**(원본 합성부터 소스로 인식되지 않는 비율)이다.")
s()
res["psr"] = {}
for enc, nm, f in (("irse", "IR-SE50 (1줄 인코더)", ism), ("arc", "ArcFace antelopev2 (3줄)", arc)):
    s(f"**{nm}** — 칸 = clean / 0.65/0.65 / 0.35/0.05 (%)")
    s()
    s("| 모델 | " + " | ".join(f"{op} (th {TH[enc][op]:.3f})" for op in OPS) + " |")
    s("|---|" + "---|" * len(OPS))
    res["psr"][enc] = {}
    for m in MODELS:
        row = []
        res["psr"][enc][m] = {}
        for op in OPS:
            th = TH[enc][op]; vals = []
            for c in COND_ALL:
                v = [f(m, c, i) for i in ids]; v = [x for x in v if x is not None and not math.isnan(x)]
                p = 100 * sum(x < th for x in v) / len(v) if v else float("nan")
                vals.append(p); res["psr"][enc][m].setdefault(op, {})[c] = {"psr": p, "n": len(v)}
            row.append(" / ".join(f"{x:.0f}" for x in vals))
        s(f"| {m} | " + " | ".join(row) + " |")
    s()
# 원본 합성이 소스로 인식되는 장만(유효 장) 놓고 본 PSR — FAR0.1%
s("**유효 장 한정 PSR (FAR 0.1%, IR-SE50)** — 원본 합성이 소스로 인식되는 장(cos ≥ 0.322)만 분모로 둔다")
s()
s("| 모델 | 유효 장 | 0.65/0.65 | 0.35/0.05 |"); s("|---|---|---|---|")
th = TH["irse"]["FAR=0.1%"]
for m in MODELS:
    val = [i for i in ids if ism(m, "clean", i) is not None and ism(m, "clean", i) >= th]
    row = []
    for c, _ in CELLS:
        v = [ism(m, c, i) for i in val if ism(m, c, i) is not None]
        row.append(f"{sum(x < th for x in v)}/{len(v)}")
    s(f"| {m} | {len(val)} | " + " | ".join(row) + " |")
s()

# ── 4. 0줄 ─────────────────────────────────────────────────────────────────
s("## 4. 0줄 — 보호본 화질 (소스 vs 보호본)")
s()
s("| 칸 | PSNR↑ | SSIM↑ | LPIPS↓ | L2↓ | L∞ 중앙 (최대) |"); s("|---|---|---|---|---|---|")
res["prot"] = {}
for c, lab in CELLS:
    rr = [Q[(c, i)] for i in ids if (c, i) in Q]
    if not rr: continue
    d = {"n": len(rr), "psnr": 10 * math.log10(1 / np.mean([fl(r["mse"]) for r in rr])),
         "ssim": float(np.mean([fl(r["ssim"]) for r in rr])), "lpips": float(np.mean([fl(r["lpips"]) for r in rr])),
         "l2": float(np.mean([fl(r["l2"]) for r in rr])), "linf_med": float(np.median([fl(r["linf"]) for r in rr])),
         "linf_max": float(max(fl(r["linf"]) for r in rr))}
    res["prot"][c] = d
    s(f"| {lab} | {d['psnr']:.2f} | {d['ssim']:.4f} | {d['lpips']:.4f} | {d['l2']:.2f} | {d['linf_med']:.0f} ({d['linf_max']:.0f}) |")
s()
s("PSNR 은 평균 MSE 로 낸 값(quality_confirm20·score_matrix256 과 같은 집계).")
s()

# ── 5. 1줄 ─────────────────────────────────────────────────────────────────
s("## 5. 1줄 — ISM · CIDR (IR-SE50, 논문 정의)")
s()
s("**모델별 ISM (clean / 0.65/0.65 / 0.35/0.05) · CIDR (0.65/0.65 → 0.35/0.05)**")
s()
s("| 계열 | 모델 | ISM clean | ISM 기준 | ISM 후보 | CIDR 기준 | CIDR 후보 |"); s("|---|---|---|---|---|---|---|")
res["line1"] = {}; ann = {}
for f, ms in FAMILY.items():
    for m in ms:
        d = {c: mean([ism(m, c, i) for i in ids]) for c in COND_ALL}
        cd = {c: mean([cidr_i(m, c, i) for i in ids]) for c, _ in CELLS}
        res["line1"][m] = {"ism": {c: d[c][0] for c in COND_ALL}, "cidr": {c: cd[c][0] for c in cd},
                           "n": {c: d[c][1] for c in COND_ALL}}
        for c, _ in CELLS:
            ann[f"{m}|{c}"] = {"cidr": cd[c][0], "ism": d[c][0]}
        s(f"| {f} | {m} | {d['clean'][0]:.3f} | {d['V065_I065'][0]:.3f} | {d['V035_I005'][0]:.3f} | "
          f"{cd['V065_I065'][0]:.3f} | {cd['V035_I005'][0]:.3f} |")
for f, ms in list(FAMILY.items()) + [("전체", MODELS)]:
    v = {c: float(np.mean([res["line1"][m]["cidr"][c] for m in ms])) for c, _ in CELLS}
    s(f"| **{f} 평균** | | | | | {v['V065_I065']:.3f} | {v['V035_I005']:.3f} |")
s()
s("**짝지은 ΔISM = ISM(0.35/0.05) − ISM(0.65/0.65), 장별 차의 평균과 95% CI** (음수 = 후보가 신원을 더 지움)")
s()
s("| 대상 | ΔISM | 95% CI | n |"); s("|---|---|---|---|")
res["dism"] = {}
for m in MODELS:
    dd = [None if (ism(m, "V035_I005", i) is None or ism(m, "V065_I065", i) is None)
          else ism(m, "V035_I005", i) - ism(m, "V065_I065", i) for i in ids]
    mu, lo, hi, n = ci(dd); res["dism"][m] = {"mean": mu, "lo": lo, "hi": hi, "n": n}
    s(f"| {m} | {mu:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {n} |")
for f, ms in list(FAMILY.items()) + [("전체 8모델", MODELS)]:
    dd = []
    for i in ids:
        v = [ism(m, "V035_I005", i) - ism(m, "V065_I065", i) for m in ms
             if ism(m, "V035_I005", i) is not None and ism(m, "V065_I065", i) is not None]
        dd.append(float(np.mean(v)) if len(v) == len(ms) else None)
    mu, lo, hi, n = ci(dd); res["dism"][f] = {"mean": mu, "lo": lo, "hi": hi, "n": n}
    s(f"| **{f}** | {mu:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {n} |")
s()
if cnt["diffface"].get("clean_r2"):
    r2 = mean([cidr_i("diffface", "clean_r2", i) for i in ids]); dr = mean([abs(ism("diffface", "clean_r2", i) - ism("diffface", "clean", i))
                                                                           for i in ids if ism("diffface", "clean_r2", i) is not None])
    s(f"DiffFace 잡음 바닥: clean 을 한 번 더 돌린 clean_r2 의 CIDR {r2[0]:.3f}, |ΔISM| 평균 {dr[0]:.3f} (n={r2[1]}). "
      "DiffFace 의 칸 차이는 이 값보다 커야 의미가 있다.")
    res["diffface_noise"] = {"cidr_r2": r2[0], "abs_dism": dr[0], "n": r2[1]}
    s()

# ── 6. 2줄·3줄 ─────────────────────────────────────────────────────────────
s("## 6. 2줄 (clean 합성 ↔ 보호본 합성) · 3줄 (소스 ↔ 보호본 합성)")
s()
s("| 모델 | 2 PSNR 기준 | 2 PSNR 후보 | 2 SSIM 기준 | 2 SSIM 후보 | 3 ArcF clean→기준→후보 | 3 VGGF clean→기준→후보 |")
s("|---|---|---|---|---|---|---|")
res["line23"] = {}
for m in MODELS:
    g = lambda c, k: mean([fl(S[(m, c, i)][k]) for i in ids if (m, c, i) in S])[0]
    d = {c: {"psnr": g(c, "psnr_cc"), "ssim": g(c, "ssim_cc")} for c, _ in CELLS}
    a3 = {c: g(c, "arc_sp") for c in COND_ALL}; v3 = {c: g(c, "vgg_sp") for c in COND_ALL}
    res["line23"][m] = {"line2": d, "arc": a3, "vgg": v3}
    s(f"| {m} | {d['V065_I065']['psnr']:.1f} | {d['V035_I005']['psnr']:.1f} | {d['V065_I065']['ssim']:.3f} | "
      f"{d['V035_I005']['ssim']:.3f} | {a3['clean']:.3f}→{a3['V065_I065']:.3f}→{a3['V035_I005']:.3f} | "
      f"{v3['clean']:.3f}→{v3['V065_I065']:.3f}→{v3['V035_I005']:.3f} |")
s()
s("2줄 PSNR 이 40 dB 안팎이면 사실상 같은 그림이다(눈으로 구별되지 않는 수준).")
s()

# ── 7. 장별 ────────────────────────────────────────────────────────────────
s("## 7. 장별 — 0줄(후보 보호본) · 1줄 ISM (clean → 후보)")
s()
s("| 장 | PSNR | LPIPS | L∞ | " + " | ".join(MODELS) + " |"); s("|---|---|---|---|" + "---|" * len(MODELS))
for i in ids:
    q = Q.get(("V035_I005", i))
    cells = []
    for m in MODELS:
        a, b = ism(m, "clean", i), ism(m, "V035_I005", i)
        cells.append("—" if a is None or b is None else f"{a:.2f}→{b:.2f}")
    s(f"| {i} | " + (f"{fl(q['psnr']):.1f} | {fl(q['lpips']):.3f} | {fl(q['linf']):.0f}" if q else "— | — | —")
      + " | " + " | ".join(cells) + " |")
s()

# ── 8. 주의 ────────────────────────────────────────────────────────────────
s("## 8. 해석 주의")
s()
s("- 20장이다. confirm20 은 τ 튜닝 풀이라 헤드라인에 쓰지 않는다. 200쌍 본실험(2단계)은 승인 뒤.")
s("- 무계 C&W 라 보호본 섭동이 비교군보다 크다(후보 칸 PSNR 은 4절 표를 본다). 예산을 맞춘 비교라고 쓰지 않는다.")
s("- GAN·Diff 스왑은 1쌍 실행이라 A1·A2(200쌍 일괄)와 장별 값이 다를 수 있다(DiffSwap z_src, InstantID 시드). 이 보고서 안의 칸 비교는 같은 방식이라 유효하다.")
s("- DiffSwap 은 원본 합성부터 약하다(confirm20 중 10장이 임계 미달) — 3절 유효 장 표를 같이 본다.")
s("- klein9b 는 실행 엔진에 따라 출력이 달라진다(memory klein9b-engine-dependence). 이 런의 DiT 스왑은 clean 포함 전부 Blackwell 한 엔진이다.")
s("- img00000025 의 0.35/0.05 보호본과 GAN·Diff 스왑은 tau_lo256 결과를 재사용했다(같은 설정·시드·러너).")
s()
s("다음: 사용자가 2절 육안 판정을 채우면, 그 결과로 τ 를 확정하거나 방향(PSNR 35 예산 최대화, 신원 항 전이 보강)을 정한다.")

open(OUT, "w").write("\n".join(L) + "\n")
json.dump(res, open(JS, "w"), ensure_ascii=False, indent=1)
json.dump(ann, open(ANN, "w"), ensure_ascii=False, indent=1)
print("\n".join(L)); print(f"-> {OUT} / {JS} / {ANN}")
