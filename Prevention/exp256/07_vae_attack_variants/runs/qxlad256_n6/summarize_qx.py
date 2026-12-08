# -*- coding: utf-8 -*-
"""qxlad256_n6 요약 — Qwen VAE τ_vae 0.10(QX010) vs FLUX.2 VAE τ_vae 0.10(fxlad256_n6 FX010), 같은 6장·시드, DiT 4모델.
score_qx.py 장별 CSV + fxlad256_n6 장별 CSV → 표(md) · 그리드 라벨(RESULT.json). 재채점 없음.
지표 정의는 score_qx.py(=score_fl.py) 그대로: 표 1 PSNR = 10·log10(1/평균 MSE), SSIM·LPIPS·L2 장별 평균,
ISM = 1 − IR-SE50 loss, CIDR = 장별 max(0, 1 − Lc/Lp) 평균(Lc 는 같은 런의 clean 합성), FR 임계 = results/fr_threshold.json.
사용: summarize_qx.py <out.md>   (이미 있으면 거부)
"""
import os, sys, csv, json, math, statistics as st
E = "/data2/deepfake/exp256"; R = f"{E}/runs/qxlad256_n6"
DQ, DF = f"{E}/results/qxlad256_n6", f"{E}/results/fxlad256_n6"
OUT = sys.argv[1]
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
MODELS = ["qwen2511", "qwen2509", "klein9b", "klein4b"]
ids = [l.strip() for l in open(f"{R}/ids_main.txt") if l.strip()]
TH = json.load(open(f"{E}/results/fr_threshold.json"))
THR = {"IR-SE50": {k: TH["IR-SE50"][k]["th"] for k in ("EER", "FAR=1%", "FAR=0.1%")},
       "ArcFace": {k: TH["ArcFace"][k]["th"] for k in ("EER", "FAR=1%", "FAR=0.1%")}}
f = lambda x: None if x in ("", None) else float(x)
def load(p):
    return {(r["cond"], r["id"]): r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}
PQ, PF = load(f"{DQ}/prot.csv"), load(f"{DF}/prot.csv")
SQ = {m: load(f"{DQ}/swap_{m}.csv") for m in MODELS}
SF = {m: load(f"{DF}/swap_{m}.csv") for m in MODELS}
CQ = [("Qwen VAE τ0.10", SQ, "QX010", PQ), ("FLUX VAE τ0.10", SF, "FX010", PF)]
JQ = {i: json.load(open(f"{R}/out/main/QX010/{i}.json")) for i in ids}
JF = {i: json.load(open(f"{E}/runs/fxlad256_n6/out/main/FX010/{i}.json")) for i in ids}

def per(S, m, cond, i):
    """한 장의 지표. 없으면 None."""
    c, p = S[m].get(("clean", i)), S[m].get((cond, i))
    if not c or not p or c.get("exists") != "1" or p.get("exists") != "1": return None
    Lc, Lp = f(c["irse_loss"]), f(p["irse_loss"])
    return {"ism0": 1 - Lc, "ism": 1 - Lp, "cidr": max(0.0, 1 - Lc / Lp) if Lp > 0 else 0.0,
            "arc0": f(c["arc_sp"]), "arc": f(p["arc_sp"]), "vgg0": f(c["vgg_sp"]), "vgg": f(p["vgg_sp"]),
            "psnr": f(p["psnr_cc"]), "ssim": f(p["ssim_cc"])}
def agg(S, m, cond):
    rows = [per(S, m, cond, i) for i in ids]
    if any(r is None for r in rows): return None
    out = {k: st.mean(r[k] for r in rows if r[k] is not None) for k in rows[0]}
    for enc, k, k0 in (("IR-SE50", "ism", "ism0"), ("ArcFace", "arc", "arc0")):
        for lv, th in THR[enc].items():
            out[f"rec_{enc}_{lv}"] = sum(r[k] >= th for r in rows)
            out[f"rec0_{enc}_{lv}"] = sum(r[k0] >= th for r in rows)
    return out
A = {(lab, m): agg(S, m, cond) for lab, S, cond, _ in CQ for m in MODELS}
fm = lambda v, p=3: "–" if v is None else f"{v:.{p}f}"

L = []; s = L.append
s("# Qwen VAE τ_vae 0.10 vs FLUX VAE τ_vae 0.10 — 같은 6장·시드, DiT 4모델\n")
s("런 `runs/qxlad256_n6` (QX010) · 사용자 질문(11-16) \"flux klein 에서 flux vae 를 0.1 까지 낮추니 유의미한 결과 — Qwen 에서도 qwen vae 를 0.1 까지 낮추면 유의미해지는지\". "
  "손실은 FX010 과 같고 VAE 만 다르다: ‖δ‖² + c·[max(0, cos(vec z_Qwen(x), vec z_Qwen(x₀)) − 0.10) + max(0, s_r50 − 0.05)], 잠재 전체(마스크 해제), "
  "무계 C&W·Adam lr .003·800스텝·bsearch 10·EOT k4(신원 항만)·seed 17730+1000k. 비교 = `runs/fxlad256_n6` FX010(FLUX.2 VAE).\n")
s(f"이미지 6장: {', '.join(ids)}\n")
s("그리드(육안 1순위): `grids/dit/grid5_<모델>_QX010.png`(행 = 장), `grids/cmp/grid5_<모델>__<장>_qxfx.png`(행 = Qwen VAE τ.10 / FLUX VAE τ.10, (4) 는 각 행 런의 원본 합성)\n")
s("## ① 원본 vs 보호본\n")
s("| 칸 | PSNR↑ | SSIM↑ | LPIPS↓ | L2↓ | L∞ 중앙 (최대) | 장별 PSNR 범위 | 달성 VAE cos | 달성 s_id | c 범위 | viol>0 |")
s("|---|---|---|---|---|---|---|---|---|---|---|")
for lab, _, cond, P in CQ:
    rows = [P.get((cond, i)) for i in ids]
    J = JQ if cond == "QX010" else JF
    if any(r is None for r in rows): s(f"| {lab} | – |"); continue
    ps = 10 * math.log10(1 / st.mean(float(r["mse"]) for r in rows))
    li = [float(r["linf"]) for r in rows]
    s(f"| {lab} | {ps:.2f} | {st.mean(float(r['ssim']) for r in rows):.4f} | {st.mean(float(r['lpips']) for r in rows):.4f} | "
      f"{st.mean(float(r['l2']) for r in rows):.2f} | {st.median(li):.0f} ({max(li):.0f}) | "
      f"{min(float(r['psnr']) for r in rows):.1f}~{max(float(r['psnr']) for r in rows):.1f} | "
      f"{min(J[i]['s_vae'] for i in ids):.3f}~{max(J[i]['s_vae'] for i in ids):.3f} | "
      f"{min(J[i]['s_id'] for i in ids):.3f}~{max(J[i]['s_id'] for i in ids):.3f} | "
      f"{min(J[i]['c'] for i in ids):g}~{max(J[i]['c'] for i in ids):g} | {sum(J[i]['viol'] > 1e-6 for i in ids)}/6 |")
s("\nVAE cos 는 각 칸이 공격한 VAE 의 잠재 전체 cos(Qwen 칸은 Qwen 잠재, FLUX 칸은 FLUX 잠재).\n")
s("## ② 원본 합성 vs 보호본 합성 (PSNR↓ / SSIM↓, 장별 평균)\n")
s("| 모델 | Qwen VAE τ0.10 | FLUX VAE τ0.10 |"); s("|---|---|---|")
for m in MODELS:
    s(f"| {m} | " + " | ".join("–" if A[(lab, m)] is None else f"{A[(lab, m)]['psnr']:.1f} / {A[(lab, m)]['ssim']:.3f}" for lab, *_ in CQ) + " |")
s("\n40 dB 안팎이면 사실상 같은 그림이다.\n")
s("## ③ 소스 vs 보호본 합성 (ISM↓ / CIDR↑)\n")
s("| 모델 | 원본 합성 ISM (Qwen 런 / FLUX 런) | Qwen VAE τ0.10 ISM / CIDR | FLUX VAE τ0.10 ISM / CIDR |"); s("|---|---|---|---|")
for m in MODELS:
    q, x = A[("Qwen VAE τ0.10", m)], A[("FLUX VAE τ0.10", m)]
    s(f"| {m} | {fm(q and q['ism0'])} / {fm(x and x['ism0'])} | "
      + " | ".join("–" if a is None else f"{a['ism']:.3f} / {a['cidr']:.3f}" for a in (q, x)) + " |")
s("\n## ④ 보호본 합성 얼굴 인식 (ArcFace cos↓ / VGG-Face cos↓)\n")
s("| 모델 | 원본 합성 (Qwen 런) | Qwen VAE τ0.10 | FLUX VAE τ0.10 |"); s("|---|---|---|---|")
for m in MODELS:
    q, x = A[("Qwen VAE τ0.10", m)], A[("FLUX VAE τ0.10", m)]
    s(f"| {m} | {fm(q and q['arc0'])} / {fm(q and q['vgg0'])} | "
      + " | ".join("–" if a is None else f"{a['arc']:.3f} / {a['vgg']:.3f}" for a in (q, x)) + " |")
s("\n### 신원 인식률 — 합성이 소스로 인식된 장 / 6 (원본 합성 → Qwen VAE τ.10 → FLUX VAE τ.10, 낮을수록 보호 성공)\n")
for enc in ("IR-SE50", "ArcFace"):
    s(f"**{enc}**\n"); s("| 모델 | " + " | ".join(f"{lv} (th {th:.3f})" for lv, th in THR[enc].items()) + " |"); s("|---|---|---|---|")
    for m in MODELS:
        q, x = A[("Qwen VAE τ0.10", m)], A[("FLUX VAE τ0.10", m)]
        s(f"| {m} | " + " | ".join(f"{q[f'rec0_{enc}_{lv}'] if q else '–'} → {q[f'rec_{enc}_{lv}'] if q else '–'} → {x[f'rec_{enc}_{lv}'] if x else '–'}"
                                   for lv in THR[enc]) + " |")
    s("")
s("## 장별 — Qwen 2종·klein9b ISM (원본 합성 → Qwen VAE τ.10 → FLUX VAE τ.10) · 2줄 PSNR (Qwen / FLUX)\n")
s("| 장 | 보호본 PSNR Qwen / FLUX | qwen2511 ISM | qwen2511 2줄 | qwen2509 ISM | qwen2509 2줄 | klein9b ISM | klein9b 2줄 |")
s("|---|---|---|---|---|---|---|---|")
for i in ids:
    row = [f"{f(PQ[('QX010', i)]['psnr']):.1f} / {f(PF[('FX010', i)]['psnr']):.1f}" if ('QX010', i) in PQ else "–"]
    for m in ("qwen2511", "qwen2509", "klein9b"):
        q, x = per(SQ, m, "QX010", i), per(SF, m, "FX010", i)
        row.append(f"{fm(q and q['ism0'], 2)} → {fm(q and q['ism'], 2)} → {fm(x and x['ism'], 2)}")
        row.append(f"{fm(q and q['psnr'], 1)} / {fm(x and x['psnr'], 1)}")
    s(f"| {i} | " + " | ".join(row) + " |")
# 런 간 clean 합성 일치(같은 엔진이면 같아야 한다)
chk = []
for m in MODELS:
    d = [abs(f(SQ[m][("clean", i)]["irse_loss"]) - f(SF[m][("clean", i)]["irse_loss"])) for i in ids
         if ("clean", i) in SQ[m] and ("clean", i) in SF[m] and SQ[m][("clean", i)]["irse_loss"] and SF[m][("clean", i)]["irse_loss"]]
    if d: chk.append(f"{m} 최대 {max(d):.4f}")
s("\n원본 합성 재현(Qwen 런 vs FLUX 런, IR-SE50 loss 장별 차): " + (", ".join(chk) if chk else "비교 불가") + ". qwen2509 는 FLUX 런에 없음.")
s("\n6장 파일럿이라 후보만 낸다. 무계 C&W 라 화질 예산은 맞추지 않았다 — 벤치마크 채택 판단은 화질 조건(FaceShield ε12 PSNR 36.6 / SSIM 0.959)과 따로 본다.")
open(OUT, "w").write("\n".join(L) + "\n")
res = {}
for (lab, m), a in A.items():
    if a: res[f"{m}|{'QX010' if lab.startswith('Qwen') else 'FX010'}"] = {"cidr": a["cidr"], "ism": a["ism"]}
json.dump(res, open(f"{R}/RESULT.json", "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT} + {R}/RESULT.json")
