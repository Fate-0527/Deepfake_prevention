# -*- coding: utf-8 -*-
"""nomask256_v035i005 1장 요약 — score_nm.py 의 장별 CSV 를 읽어 표(md)와 그리드 라벨(RESULT.json)을 만든다.
사용: summarize_nm.py <out.md>   (이미 있으면 거부)
지표 정의는 score_nm.py(=score_t5.py) 그대로: ISM = 1 − IR-SE50 loss, CIDR = max(0, 1 − Lc/Lp), FR 판정 임계 = results/fr_threshold.json.
"""
import os, sys, csv, json, math
E = "/data2/deepfake/exp256"; R = f"{E}/runs/nomask256_v035i005"; D = f"{E}/results/nomask256_v035i005"
OUT = sys.argv[1]
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
MODELS = ["simswap", "blendswap", "uniface", "instantid", "diffswap", "diffface", "qwen2511", "klein9b"]
FAM = {"simswap": "GAN", "blendswap": "GAN", "uniface": "GAN", "instantid": "Diff", "diffswap": "Diff", "diffface": "Diff",
       "qwen2511": "DiT", "klein9b": "DiT"}
CONDS = [("M_V035_I005", "마스크(대조)"), ("N_V035_I005", "마스크 해제")]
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
s(f"# 마스크 해제 1장 파일럿 — τ 0.35/0.05, {sid} × 8모델\n")
s("런 `runs/nomask256_v035i005` · 사용자 지시(11-15) \"VAE 얼굴 마스크하지 말고 tau 0.35, 0.05로 파일럿 이미지 실험 하나\". "
  "M = 기존 얼굴 마스크(대조, 같은 시드), N = 마스크 해제(VAE 항을 잠재 전체 cos 에). 그 외 설정은 T5 와 같다(무계 C&W, r50 단독, EOT k4, bsearch 10, seed 17730).\n")
s("## 그리드 (육안 1순위)\n")
s("- 모델별 행: `runs/nomask256_v035i005/grids/grid5_N_V035_I005__img00000025.png`(마스크 해제), `grid5_M_V035_I005__img00000025.png`(대조)")
s("- 모델마다 두 칸 나란히: `grids/by_model/grid5_<모델>__img00000025_nm.png` (행 = 마스크 대조 / 마스크 해제, (4) 원본 합성은 같은 그림)\n")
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
    s(f"| {FAM[m]} | {m} | {ism['clean']:.3f} | {ism['M_V035_I005']:.3f} | {ism['N_V035_I005']:.3f} | "
      f"{cidr['M_V035_I005']:.3f} | {cidr['N_V035_I005']:.3f} | {J(ism['clean'])}/{J(ism['M_V035_I005'])}/{J(ism['N_V035_I005'])} | "
      f"{arc['clean']:.3f}→{arc['M_V035_I005']:.3f}→{arc['N_V035_I005']:.3f} | {p2['M_V035_I005']:.1f}/{p2['N_V035_I005']:.1f} |")
s("\n2줄 PSNR = 원본 합성 ↔ 보호본 합성(40 dB 안팎이면 사실상 같은 그림). 1장이라 후보만 낸다 — 채택은 20장 확인 뒤.")
eq = [l for l in open(f"{R}/out/main/run.log") if "동등성" in l]
if eq: s(f"\n대조 칸 재현(같은 시드, tau_lo256 대비): `{eq[-1].strip()}`")
open(OUT, "w").write("\n".join(L) + "\n")
json.dump(res, open(f"{R}/RESULT.json", "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT} + {R}/RESULT.json")
