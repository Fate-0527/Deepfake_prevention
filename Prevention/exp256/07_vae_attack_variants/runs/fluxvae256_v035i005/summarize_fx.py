# -*- coding: utf-8 -*-
"""fluxvae256_v035i005 1장 요약 — nomask256_v035i005/summarize_nm.py 복사본. score_fx.py 장별 CSV → 표(md)·그리드 라벨(RESULT.json).
추가: nomask256 결과가 있으면 2×2(VAE × 마스크) 비교표를 덧붙이고, 그 칸들의 라벨도 RESULT.json 에 합친다(4줄 그리드용).
사용: summarize_nm.py <out.md>   (이미 있으면 거부)
지표 정의는 score_nm.py(=score_t5.py) 그대로: ISM = 1 − IR-SE50 loss, CIDR = max(0, 1 − Lc/Lp), FR 판정 임계 = results/fr_threshold.json.
"""
import os, sys, csv, json, math
E = "/data2/deepfake/exp256"; R = f"{E}/runs/fluxvae256_v035i005"; D = f"{E}/results/fluxvae256_v035i005"
NR, ND = f"{E}/runs/nomask256_v035i005", f"{E}/results/nomask256_v035i005"
OUT = sys.argv[1]
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
MODELS = ["simswap", "blendswap", "uniface", "instantid", "diffswap", "diffface", "qwen2511", "klein9b"]
FAM = {"simswap": "GAN", "blendswap": "GAN", "uniface": "GAN", "instantid": "Diff", "diffswap": "Diff", "diffface": "Diff",
       "qwen2511": "DiT", "klein9b": "DiT"}
CONDS = [("F_M_V035_I005", "FLUX.2 VAE·마스크"), ("F_N_V035_I005", "FLUX.2 VAE·마스크 해제")]
TH = json.load(open(f"{E}/results/fr_threshold.json"))
TI, TA = TH["IR-SE50"]["FAR=0.1%"]["th"], TH["ArcFace"]["FAR=0.1%"]["th"]
sid = "img00000025"

prot = {r["cond"]: r for r in csv.DictReader(open(f"{D}/prot.csv"))}
atk = {c: json.load(open(f"{R}/out/main/{c}/{sid}.json")) for c, _ in CONDS}
sw = {}
for m in MODELS:
    for r in csv.DictReader(open(f"{D}/swap_{m}.csv")):
        sw[(m, r["cond"])] = r
f = lambda x: float(x) if x not in ("", None) else float("nan")
L = []; s = L.append
s(f"# FLUX.2 VAE 교란 1장 파일럿 — τ 0.35/0.05, {sid} × 8모델\n")
s("런 `runs/fluxvae256_v035i005` · 사용자 지시(11-15) \"qwen encoder 에서 vae 를 교란하는 게 아니라 flux vae encoder 를 교란하는 방법도\". "
  "VAE 항을 FLUX.2 VAE(klein 4B·9B 공통 인코더, `attack_cw_vaesel.py --vae flux2`)로 계산. F_M = 얼굴영역 잠재, F_N = 잠재 전체. "
  "그 외 설정은 nomask256(Qwen VAE) 칸과 같다(무계 C&W, r50 단독, EOT k4, bsearch 10, seed 17730). τ_vae 0.35 는 인코더마다 다른 공간이라 같은 세기가 아니다.\n")
s("## 그리드 (육안 1순위)\n")
s("- 모델별 행: `runs/fluxvae256_v035i005/grids/grid5_F_N_V035_I005__img00000025.png`(마스크 해제), `grid5_F_M_V035_I005__img00000025.png`(마스크)")
s("- 2×2 한눈에: `grids/by_model/grid5_<모델>__img00000025_2x2.png` (행 = Qwen·마스크 / Qwen·해제 / FLUX·마스크 / FLUX·해제, (4) 는 각 행이 속한 런의 원본 합성)\n")
s("## 0줄 — 보호본 (소스 vs 보호본)\n")
s("| 칸 | PSNR | SSIM | LPIPS | L2 | L∞ | s_vae | s_id | c | viol |")
s("|---|---|---|---|---|---|---|---|---|---|")
for c, lab in CONDS:
    p, a = prot[c], atk[c]
    s(f"| {lab} | {f(p['psnr']):.2f} | {f(p['ssim']):.4f} | {f(p['lpips']):.4f} | {f(p['l2']):.2f} | {f(p['linf']):.0f} | "
      f"{a['s_vae']:.3f} | {a['s_id']:.3f} | {a.get('c')} | {a['viol']:.1e} |")
s("\ns_vae 는 칸마다 기준이 다르다: M 은 얼굴영역 잠재 cos, N 은 잠재 전체 cos.\n")
s(f"## 1~3줄 — 모델별 (FR 판정: IR-SE50 < {TI:.3f}, ArcFace < {TA:.3f} 이면 '소스 아님' = 보호 성공)\n")
s("| 계열 | 모델 | ISM clean | ISM 마스크 | ISM 해제 | CIDR 마스크 | CIDR 해제 | IR-SE50 판정 (clean/마스크/해제) | ArcF clean→마스크→해제 | 2줄 PSNR 마스크/해제 |")
s("|---|---|---|---|---|---|---|---|---|---|")
res = {}
for m in MODELS:
    rc = sw[(m, "clean")]; Lc = f(rc["irse_loss"])
    ism = {"clean": 1 - Lc}; cidr = {}; arc = {"clean": f(rc["arc_sp"])}; p2 = {}
    for c, _ in CONDS:
        r = sw[(m, c)]; Lp = f(r["irse_loss"])
        ism[c] = 1 - Lp; cidr[c] = max(0.0, 1 - Lc / Lp) if Lp > 0 else float("nan")
        arc[c] = f(r["arc_sp"]); p2[c] = f(r["psnr_cc"])
        res[f"{m}|{c}"] = {"cidr": cidr[c], "ism": ism[c]}
    res[f"{m}|clean"] = {"ism": ism["clean"]}
    J = lambda v: "소스" if v >= TI else "**아님**"
    s(f"| {FAM[m]} | {m} | {ism['clean']:.3f} | {ism['F_M_V035_I005']:.3f} | {ism['F_N_V035_I005']:.3f} | "
      f"{cidr['F_M_V035_I005']:.3f} | {cidr['F_N_V035_I005']:.3f} | {J(ism['clean'])}/{J(ism['F_M_V035_I005'])}/{J(ism['F_N_V035_I005'])} | "
      f"{arc['clean']:.3f}→{arc['F_M_V035_I005']:.3f}→{arc['F_N_V035_I005']:.3f} | {p2['F_M_V035_I005']:.1f}/{p2['F_N_V035_I005']:.1f} |")
s("\n2줄 PSNR = 원본 합성 ↔ 보호본 합성(40 dB 안팎이면 사실상 같은 그림). 1장이라 후보만 낸다 — 채택은 20장 확인 뒤.")
eq = [l for l in open(f"{R}/out/main/run.log") if "동등성" in l]
if eq: s(f"\n참고 로그: `{eq[-1].strip()}`")
# ── 2×2 비교 (nomask256 결과가 있으면) ──
QC = [("M_V035_I005", "Qwen·마스크"), ("N_V035_I005", "Qwen·해제")]
if all(os.path.exists(f"{ND}/{x}.csv") for x in ["prot"] + [f"swap_{m}" for m in MODELS]):
    nprot = {r["cond"]: r for r in csv.DictReader(open(f"{ND}/prot.csv"))}
    nsw = {}
    for m in MODELS:
        for r in csv.DictReader(open(f"{ND}/swap_{m}.csv")): nsw[(m, r["cond"])] = r
    ALL = [(c, l, nprot, nsw) for c, l in QC] + [(c, l, prot, sw) for c, l in CONDS]
    s("\n## 2×2 비교 — VAE 인코더 × 마스크 (같은 이미지·시드·τ)\n")
    s("| | " + " | ".join(l for _, l, _, _ in ALL) + " |"); s("|---|" + "---|" * len(ALL))
    s("| 보호본 PSNR | " + " | ".join(f"{f(P[c]['psnr']):.2f}" for c, _, P, _ in ALL) + " |")
    s("| 보호본 LPIPS | " + " | ".join(f"{f(P[c]['lpips']):.4f}" for c, _, P, _ in ALL) + " |")
    s("| 보호본 L∞ | " + " | ".join(f"{f(P[c]['linf']):.0f}" for c, _, P, _ in ALL) + " |")
    for m in MODELS:
        cells_ = []
        for c, _, P, S in ALL:
            r, rc = S[(m, c)], S[(m, "clean")]
            cells_.append(f"{1 - f(r['irse_loss']):.3f} ({1 - f(rc['irse_loss']):.3f}) · {f(r['psnr_cc']):.1f}dB")
        s(f"| {m} ISM (clean) · 2줄 | " + " | ".join(cells_) + " |")
    s("\nISM = IR-SE50 cos(소스, 보호본 합성), 괄호 = 그 런의 원본 합성 ISM. 2줄 = 원본 합성 ↔ 보호본 합성 PSNR.")
    nres = f"{NR}/RESULT.json"
    if os.path.exists(nres):
        for k, v in json.load(open(nres)).items():
            if not k.endswith("|clean"): res.setdefault(k, v)
open(OUT, "w").write("\n".join(L) + "\n")
json.dump(res, open(f"{R}/RESULT.json", "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT} + {R}/RESULT.json")
