# -*- coding: utf-8 -*-
"""fxlad256_n6 요약 — score_fl.py 장별 CSV → 표(md)·그리드 라벨(json).
사용: summarize_fl.py <out.md> [csv_dir] [모델,모델,...]     (out.md 가 이미 있으면 거부)
  기본: csv_dir = results/fxlad256_n6, 모델 9종 → 라벨 runs/fxlad256_n6/RESULT.json
  모델을 주면(중간 보고, 예: DiT 3종) 라벨은 RESULT_<csv_dir 이름>.json 에 따로 쓴다.
사용자 지정 출력 순서(11-15): ① 원본 vs 보호본  ② 원본 합성 vs 보호본 합성  ③ 소스 vs 보호본 합성  ④ 보호본 합성 신원 인식률.
지표 정의는 score_fl.py(= score_t5 계열) 그대로: ISM = 1 − IR-SE50 loss, CIDR = 장별 max(0, 1 − Lc/Lp) 평균,
보호본 PSNR 집계 = 10·log10(1/평균 MSE), 2줄 PSNR·SSIM 은 장별 평균. 인식률 = cos(소스, 합성) ≥ 임계인 장의 비율
(임계 = results/fr_threshold.json, CelebA-HQ 신원으로 직접 유도; VGG-Face 는 교정된 임계가 없어 코사인만).
"""
import os, sys, csv, json, math, statistics as st
E = "/data2/deepfake/exp256"; R = f"{E}/runs/fxlad256_n6"
OUT = sys.argv[1]
D = sys.argv[2] if len(sys.argv) > 2 else f"{E}/results/fxlad256_n6"
ALLM = ["simswap", "blendswap", "uniface", "instantid", "diffswap", "diffface", "qwen2511", "klein9b", "klein4b"]
MODELS = sys.argv[3].split(",") if len(sys.argv) > 3 else ALLM
LABEL = f"{R}/RESULT.json" if MODELS == ALLM else f"{R}/RESULT_{os.path.basename(D.rstrip('/'))}.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
FAM = dict(simswap="GAN", blendswap="GAN", uniface="GAN", instantid="Diff", diffswap="Diff", diffface="Diff",
           qwen2511="DiT", klein9b="DiT", klein4b="DiT")
CONDS = [("FX035", "τ_vae 0.35"), ("FX020", "τ_vae 0.20"), ("FX010", "τ_vae 0.10")]
CC = [c for c, _ in CONDS]; ALLC = ["clean"] + CC
ids = [l.strip() for l in open(f"{R}/ids_main.txt") if l.strip()]; N = len(ids)
TH = json.load(open(f"{E}/results/fr_threshold.json"))
OPS = ["EER", "FAR=1%", "FAR=0.1%"]
f = lambda x: float(x) if x not in ("", None) else float("nan")
prot = {(r["cond"], r["id"]): r for r in csv.DictReader(open(f"{D}/prot.csv"))}
atk = {(c, i): json.load(open(f"{R}/out/main/{c}/{i}.json")) for c in CC for i in ids}
sw = {}
for m in MODELS:
    for r in csv.DictReader(open(f"{D}/swap_{m}.csv")): sw[(m, r["cond"], r["id"])] = r
def col(m, c, k): return [f(sw[(m, c, i)][k]) for i in ids]
def mean(v): v = [x for x in v if x == x]; return st.mean(v) if v else float("nan")
ism = {(m, c): [1 - x for x in col(m, c, "irse_loss")] for m in MODELS for c in ALLC}
arc = {(m, c): col(m, c, "arc_sp") for m in MODELS for c in ALLC}
vgg = {(m, c): col(m, c, "vgg_sp") for m in MODELS for c in ALLC}

L = []; s = L.append
s(f"# FLUX.2 VAE 손실(얼굴 마스크 없음) τ 사다리 — {N}장 × {len(MODELS)}모델" + ("" if MODELS == ALLM else " (중간 보고: " + ", ".join(MODELS) + ")") + "\n")
s("런 `runs/fxlad256_n6` · 손실 = ‖δ‖² + c·(max(0, cos_FLUX.2(잠재 전체) − τ_vae) + max(0, cos_r50(신원) − 0.05)), "
  "`attack_cw_vaesel.py --vae flux2 --no_face_mask`, 무계 C&W·EOT k4·bsearch 10·seed 17730+1000k. Qwen VAE 는 손실에 없다.\n")
s(f"이미지 {N}장: {', '.join(ids)} (img00000025 의 τ 0.35 는 fluxvae256 F_N 사본)\n")
s("그리드(육안 1순위): `grids/dit/grid5_<모델>_<칸>.png`(행 = 장), `grids/dit_ladder/grid5_<모델>__<장>_ladder.png`(행 = τ), `grids/all/grid5_<칸>__<장>.png`(행 = 모델)\n")

s("## ① 원본 vs 보호본 (소스 ↔ 보호본)\n")
s("| 칸 | PSNR↑ | SSIM↑ | LPIPS↓ | L2↓ | L∞ 중앙 (최대) | PSNR 장별 최저 | 달성 VAE cos | viol>0 |")
s("|---|---|---|---|---|---|---|---|---|")
for c, lab in CONDS:
    P = [prot[(c, i)] for i in ids]; A = [atk[(c, i)] for i in ids]
    mse = st.mean(f(p["mse"]) for p in P)
    s(f"| {lab} | {10*math.log10(1/mse):.2f} | {st.mean(f(p['ssim']) for p in P):.4f} | {st.mean(f(p['lpips']) for p in P):.4f} | "
      f"{st.mean(f(p['l2']) for p in P):.2f} | {st.median(f(p['linf']) for p in P):.0f} ({max(f(p['linf']) for p in P):.0f}) | "
      f"{min(f(p['psnr']) for p in P):.2f} | {min(a['s_vae'] for a in A):.3f}~{max(a['s_vae'] for a in A):.3f} | {sum(a['viol'] > 1e-6 for a in A)}/{N} |")

s("\n## ② 원본 합성 vs 보호본 합성 (clean 합성 ↔ 보호본 합성, 장별 평균)\n")
s("| 계열 | 모델 | PSNR .35 | PSNR .20 | PSNR .10 | SSIM .35 | SSIM .20 | SSIM .10 |")
s("|---|---|---|---|---|---|---|---|")
for m in MODELS:
    s(f"| {FAM[m]} | {m} | " + " | ".join(f"{mean(col(m, c, 'psnr_cc')):.1f}" for c in CC) + " | "
      + " | ".join(f"{mean(col(m, c, 'ssim_cc')):.3f}" for c in CC) + " |")
s("\n40 dB 안팎이면 사실상 같은 그림이다.")

s("\n## ③ 소스 vs 보호본 합성 (장별 평균, clean → .35 → .20 → .10)\n")
s("| 계열 | 모델 | ISM (IR-SE50) | CIDR .35/.20/.10 | ArcFace cos | VGG-Face cos |")
s("|---|---|---|---|---|---|")
res = {}
for m in MODELS:
    Lc = [1 - v for v in ism[(m, "clean")]]
    cid = {}
    for c in CC:
        Lp = [1 - v for v in ism[(m, c)]]
        cid[c] = st.mean(max(0.0, 1 - a / b) for a, b in zip(Lc, Lp))
        res[f"{m}|{c}"] = {"cidr": cid[c], "ism": mean(ism[(m, c)])}
    res[f"{m}|clean"] = {"ism": mean(ism[(m, "clean")])}
    ar = lambda d: "→".join(f"{mean(d[(m, c)]):.3f}" for c in ALLC)
    s(f"| {FAM[m]} | {m} | {ar(ism)} | " + "/".join(f"{cid[c]:.3f}" for c in CC) + f" | {ar(arc)} | {ar(vgg)} |")

s(f"\n## ④ 보호본 합성 신원 인식률 — 합성이 소스로 인식된 장 / {N} (낮을수록 보호 성공)\n")
for enc, key, d in (("IR-SE50", "IR-SE50", ism), ("ArcFace (antelopev2)", "ArcFace", arc)):
    ths = {op: TH[key][op]["th"] for op in OPS}
    s(f"**{enc}** — 칸 = clean / .35 / .20 / .10 (clean = 보호 전 기준 인식률)\n")
    s("| 모델 | " + " | ".join(f"{op} (th {ths[op]:.3f})" for op in OPS) + " |"); s("|---|" + "---|" * len(OPS))
    for m in MODELS:
        cells_ = []
        for op in OPS:
            cells_.append(" / ".join(f"{sum(v >= ths[op] for v in d[(m, c)] if v == v)}" for c in ALLC))
        s(f"| {m} | " + " | ".join(cells_) + " |")
    tot = {c: sum(v >= ths["FAR=0.1%"] for m in MODELS for v in d[(m, c)] if v == v) for c in ALLC}
    s(f"\n{enc} FAR 0.1% 전체 인식률: " + " · ".join(f"{c} {tot[c]}/{N*len(MODELS)} ({100*tot[c]/(N*len(MODELS)):.0f}%)" for c in ALLC) + "\n")

if any(m.startswith("klein") for m in MODELS):
    s("## 장별 — klein (ISM clean→.35→.20→.10 · 2줄 PSNR .35/.20/.10) 와 보호본 PSNR\n")
    km = [m for m in MODELS if m.startswith("klein")]
    s("| 장 | 보호본 PSNR .35/.20/.10 | " + " | ".join(f"{m} ISM | {m} 2줄" for m in km) + " |")
    s("|---|---|" + "---|---|" * len(km))
    for k, i in enumerate(ids):
        pp = "/".join(f"{f(prot[(c, i)]['psnr']):.1f}" for c in CC)
        row = []
        for m in km:
            row.append("→".join(f"{ism[(m, c)][k]:.2f}" for c in ALLC))
            row.append("/".join(f"{f(sw[(m, c, i)]['psnr_cc']):.1f}" for c in CC))
        s(f"| {i} | {pp} | " + " | ".join(row) + " |")
s(f"\n{N}장 파일럿이라 후보만 낸다(채택은 20장 확인 뒤). 흰 무늬 여부는 그리드 육안으로 판정한다. 이 손실은 Qwen VAE 를 건드리지 않는다(fluxvae256 독립 측정: Qwen 잠재 cos .99).")
open(OUT, "w").write("\n".join(L) + "\n")
json.dump(res, open(LABEL, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT} + {LABEL}")
