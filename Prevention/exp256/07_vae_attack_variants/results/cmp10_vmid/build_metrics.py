# [cmp10: vmid 8칸(VAE × 마스크 × 신원 인코더) — 칸 원값은 results/<VM_RUN>/ (기본 vmid256_p1). cmp7_t5_n20/build_metrics.py 사본]
# -*- coding: utf-8 -*-
"""4방법 비교용 metrics.json (make_t200_tables 형식: agg[m][g]{psnr,ssim,ism,cidr,arc,vgg,n}, qual[g]{psnr,ssim}) — 기존 장별 CSV 에서 읽기만 한다.
CIDR = 장별 max(0, 1 − Lc/Lp) 평균, Lc 는 그 방법이 속한 런의 clean 합성(런 간 clean 일치 확인, DiffFace 만 재실행 잡음). 한 장이라도 없으면 그 칸은 None.
사용: [VM_RUN=vmid256_p1] build_metrics.py <ids 쉼표> <out.json> <방법 키 쉼표: fs12,qmr,qmi,qnr,qni,fmr,fmi,fnr,fni>"""
import csv, json, sys, os, math, statistics as st
R = "/data2/deepfake/exp256/results"
M = ["simswap", "blendswap", "uniface", "instantid", "diffswap", "diffface", "qwen2509", "qwen2511", "klein4b", "klein9b"]
METH = [("fs12", "FaceShield (ε=12)", "m256", "fs12"), ("cw8", "CW-8 (Qwen VAE, mask, r50)", "m256", "o800e8"),
        ("t5", "Original CW τ0.35/0.05", "t5", "V035_I005"),
        ("fx010", "FLUX VAE τ0.10 + r50", "fx", "FX010"), ("u005", "Ensemble ID τ0.05", "dc", "U005"),
        ("qmr", "Qwen·마스크·r50", "vm", "QMR"), ("qmi", "Qwen·마스크·IRSE", "vm", "QMI"),
        ("qnr", "Qwen·해제·r50", "vm", "QNR"), ("qni", "Qwen·해제·IRSE", "vm", "QNI"),
        ("fmr", "FLUX·마스크·r50", "vm", "FMR"), ("fmi", "FLUX·마스크·IRSE", "vm", "FMI"),
        ("fnr", "FLUX·해제·r50", "vm", "FNR"), ("fni", "FLUX·해제·IRSE", "vm", "FNI")]
VM = os.environ.get("VM_RUN", "vmid256_p1")
SEL = sys.argv[3].split(",")
METH = [x for x in METH if x[0] in SEL]
assert len(METH) == len(SEL), ("모르는 방법 키", SEL)
SW = {"t5": lambda m: (f"{R}/t5fill256/swap_{m}.csv" if m in ("qwen2509", "klein4b") else f"{R}/t5_v035i005/swap_{m}.csv"), "m256": lambda m: f"{R}/matrix256/{m}.csv", "fx": lambda m: f"{R}/fxlad256_n6/swap_{m}.csv", "dc": lambda m: f"{R}/decoy256_p1/swap_{m}.csv", "vm": lambda m: f"{R}/{VM}/swap_{m}.csv"}
PR = {"t5": f"{R}/t5_v035i005/prot.csv", "m256": f"{R}/matrix256/prot.csv", "fx": f"{R}/fxlad256_n6/prot.csv", "dc": f"{R}/decoy256_p1/prot.csv", "vm": f"{R}/{VM}/prot.csv"}
ids = sys.argv[1].split(","); OUT = sys.argv[2]
def load(p):
    try: return {(r["cond"], r["id"]): r for r in csv.DictReader(open(p))}
    except FileNotFoundError: return {}
f = lambda x: None if x in ("", None) else float(x)
agg = {m: {} for m in M}; qual = {}
for m in M:
    d = load(SW["m256"](m)); rows = [d.get(("clean", i)) for i in ids]
    agg[m]["clean"] = None if any(r is None for r in rows) else {
        "ism": st.mean(1 - f(r["irse_loss"]) for r in rows), "arc": st.mean(f(r["arc_sp"]) for r in rows),
        "vgg": st.mean(f(r["vgg_sp"]) for r in rows), "n": len(rows)}
    for g, _, src, cond in METH:
        d = load(SW[src](m)); C = [d.get(("clean", i)) for i in ids]; P = [d.get((cond, i)) for i in ids]
        if any(r is None for r in C + P): agg[m][g] = None; continue
        cid = [max(0.0, 1 - f(c["irse_loss"]) / f(p["irse_loss"])) for c, p in zip(C, P)]
        agg[m][g] = {"psnr": st.mean(f(p["psnr_cc"]) for p in P), "ssim": st.mean(f(p["ssim_cc"]) for p in P),
                     "ism": st.mean(1 - f(p["irse_loss"]) for p in P), "cidr": st.mean(cid),
                     "arc": st.mean(f(p["arc_sp"]) for p in P), "vgg": st.mean(f(p["vgg_sp"]) for p in P), "n": len(P)}
for g, _, src, cond in METH:
    P = load(PR[src]); rows = [P.get((cond, i)) for i in ids]
    # 표 1 PSNR = 10·log10(1/평균 MSE) — t200 벤치마크 표·T5 슬라이드와 같은 정의(장별 PSNR 평균 아님)
    qual[g] = None if any(r is None for r in rows) else {"psnr": 10 * math.log10(1 / st.mean(float(r["mse"]) for r in rows)),
                                                         "ssim": st.mean(float(r["ssim"]) for r in rows), "n": len(rows)}
json.dump({"ids": ids, "defs": [(g, lab) for g, lab, _, _ in METH], "agg": agg, "qual": qual}, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT)
