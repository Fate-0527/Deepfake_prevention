# -*- coding: utf-8 -*-
"""decoy256_p1 1장 요약 — score_dc.py 장별 CSV + score_decoy_sim.py → 표(md)·그리드 라벨(RESULT.json). 사용: summarize_dc.py <out.md> (있으면 거부)
출력 순서(사용자 지정 11-15): ① 원본 vs 보호본 ② 원본 합성 vs 보호본 합성 ③ 소스 vs 보호본 합성 ④ 보호본 합성 신원 인식률, 그리고 ⑤ 디코이 쪽으로 갔는가.
정의는 score_dc.py(score_t5 계열) 그대로. 인식 = cos(소스, 합성) ≥ 임계(results/fr_threshold.json)."""
import os, sys, csv, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/decoy256_p1"; D = f"{E}/results/decoy256_p1"
OUT = sys.argv[1]
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
MODELS = ["simswap", "blendswap", "uniface", "instantid", "diffswap", "diffface", "qwen2511", "klein9b"]
FAM = dict(simswap="GAN", blendswap="GAN", uniface="GAN", instantid="Diff", diffswap="Diff", diffface="Diff", qwen2511="DiT", klein9b="DiT")
CONDS = [("D030", "디코이 .30"), ("D050", "디코이 .50"), ("D070", "디코이 .70"), ("U005", "무목표 .05")]
CC = [c for c, _ in CONDS]; ALLC = ["clean"] + CC; sid = "img00000025"
TH = json.load(open(f"{E}/results/fr_threshold.json")); OPS = ["EER", "FAR=1%", "FAR=0.1%"]
f = lambda x: float(x) if x not in ("", None) else float("nan")
prot = {r["cond"]: r for r in csv.DictReader(open(f"{D}/prot.csv"))}
atk = {c: json.load(open(f"{R}/out/main/{c}/{sid}.json")) for c in CC}
sw = {}
for m in MODELS:
    for r in csv.DictReader(open(f"{D}/swap_{m}.csv")): sw[(m, r["cond"])] = r
dsim = {(r["what"], r["cond"]): r for r in csv.DictReader(open(f"{D}/decoy_sim.csv"))}
L = []; s = L.append
s(f"# 디코이 표적 신원 항 1장 파일럿 — {sid} × 8모델\n")
s("런 `runs/decoy256_p1` · 사용자 지시(11-15) \"디코이 방법 1장으로 실험해보자\". `attack_cw_decoy.py --decoy_img`: 신원 항을 무목표(소스와 cos ≤ τ)에서 "
  "표적(디코이와 cos ≥ τ, 세 인코더 r50·IRSE-101 ImageNet·IRSE-101 SimSwap 전처리 모두)으로. VAE 항 끔(w_vae 0). 무계 C&W·EOT k4·bsearch 10·seed 17730.")
s(f"디코이: VGGFace2 n000018_0001_01(정면 중년 남성, 256 리사이즈) `{os.path.relpath(json.load(open(R + '/config.json'))['decoy']['local'], E)}`\n")
s("그리드: `grids/grid5_<칸>__img00000025.png`(행 = 모델), `grids/by_model/grid5_<모델>__img00000025_dc.png`(행 = 칸)\n")
s("## ① 원본 vs 보호본\n")
s("| 칸 | PSNR↑ | SSIM↑ | LPIPS↓ | L2↓ | L∞ | 달성 신원 값 | viol | c |"); s("|---|---|---|---|---|---|---|---|---|")
for c, lab in CONDS:
    p, a = prot[c], atk[c]
    sv = f"디코이 min cos {-a['s_id']:.3f}" if c.startswith("D") else f"소스 max cos {a['s_id']:.3f}"
    s(f"| {lab} | {f(p['psnr']):.2f} | {f(p['ssim']):.4f} | {f(p['lpips']):.4f} | {f(p['l2']):.2f} | {f(p['linf']):.0f} | {sv} | {a['viol']:.1e} | {a.get('c')} |")
s("\n## ② 원본 합성 vs 보호본 합성 (PSNR / SSIM)\n")
s("| 계열 | 모델 | " + " | ".join(l for _, l in CONDS) + " |"); s("|---|---|" + "---|" * len(CC))
for m in MODELS:
    s(f"| {FAM[m]} | {m} | " + " | ".join(f"{f(sw[(m, c)]['psnr_cc']):.1f} / {f(sw[(m, c)]['ssim_cc']):.3f}" for c in CC) + " |")
s("\n## ③ 소스 vs 보호본 합성 (clean → .30 → .50 → .70 → 무목표)\n")
s("| 계열 | 모델 | ISM (IR-SE50) | CIDR .30/.50/.70/무목표 | ArcFace cos | VGG-Face cos |"); s("|---|---|---|---|---|---|")
res = {}
for m in MODELS:
    Lc = f(sw[(m, "clean")]["irse_loss"])
    cid = {c: max(0.0, 1 - Lc / f(sw[(m, c)]["irse_loss"])) for c in CC}
    for c in CC: res[f"{m}|{c}"] = {"cidr": cid[c], "ism": 1 - f(sw[(m, c)]["irse_loss"])}
    res[f"{m}|clean"] = {"ism": 1 - Lc}
    g = lambda k, t=lambda x: x: "→".join(f"{t(f(sw[(m, c)][k])):.3f}" for c in ALLC)
    s(f"| {FAM[m]} | {m} | {g('irse_loss', lambda x: 1 - x)} | " + "/".join(f"{cid[c]:.3f}" for c in CC) + f" | {g('arc_sp')} | {g('vgg_sp')} |")
s("\n## ④ 보호본 합성 신원 인식률 — 소스로 인식되면 ●, 아니면 ○ (칸 순서 clean / .30 / .50 / .70 / 무목표)\n")
for enc, key, col in (("IR-SE50", "IR-SE50", "irse_loss"), ("ArcFace (antelopev2)", "ArcFace", "arc_sp")):
    ths = {op: TH[key][op]["th"] for op in OPS}
    s(f"**{enc}**\n"); s("| 모델 | " + " | ".join(f"{op} (th {ths[op]:.3f})" for op in OPS) + " |"); s("|---|" + "---|" * len(OPS))
    val = lambda m, c: (1 - f(sw[(m, c)][col])) if col == "irse_loss" else f(sw[(m, c)][col])
    for m in MODELS:
        s(f"| {m} | " + " | ".join("".join("●" if val(m, c) >= ths[op] else "○" for c in ALLC) for op in OPS) + " |")
    tot = {c: sum(val(m, c) >= ths["FAR=0.1%"] for m in MODELS) for c in ALLC}
    s(f"\n{enc} FAR 0.1% 인식률: " + " · ".join(f"{c} {tot[c]}/8" for c in ALLC) + "\n")
s("## ⑤ 디코이 쪽으로 갔는가 — cos(디코이, X) (IR-SE50 / ArcFace)\n")
d = lambda w, c: f"{f(dsim[(w, c)]['irse_cos_decoy']):.3f} / {f(dsim[(w, c)]['arc_cos_decoy']):.3f}" if (w, c) in dsim else "—"
s(f"- 소스: {d('source', '-')} · 보호본: " + " · ".join(f"{c} {d('protected', c)}" for c in CC) + "\n")
s("| 모델 | " + " | ".join(ALLC) + " |"); s("|---|" + "---|" * len(ALLC))
for m in MODELS: s(f"| {m} | " + " | ".join(d(m, c) for c in ALLC) + " |")
s(f"\n참고 임계(FAR 0.1%): IR-SE50 {TH['IR-SE50']['FAR=0.1%']['th']:.3f} · ArcFace {TH['ArcFace']['FAR=0.1%']['th']:.3f} — 넘으면 인식기가 '디코이 본인'으로 본다. 1장이라 후보만 낸다.")
open(OUT, "w").write("\n".join(L) + "\n")
json.dump(res, open(f"{R}/RESULT.json", "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}")
