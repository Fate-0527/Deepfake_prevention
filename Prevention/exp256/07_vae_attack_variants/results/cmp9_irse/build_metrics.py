# -*- coding: utf-8 -*-
"""[cmp8_origdeep/build_metrics.py 사본 — 방법 목록에 irs256_p1(IRSE-101 단독 2칸)만 추가] 기존 장별 CSV 에서 읽기만 한다.
사용: build_metrics.py <ids 쉼표> <out.json> <방법 키 쉼표: fs12,t5,od1,od2,irs1,irs2>"""
import csv, json, sys, math, statistics as st
R = "/data2/deepfake/exp256/results"
M = ["simswap", "blendswap", "uniface", "instantid", "diffswap", "diffface", "qwen2509", "qwen2511", "klein4b", "klein9b"]
METH = [("fs12", "FaceShield (ε=12)", "m256", "fs12"),
        ("t5", "CW r50 τ.35/.05 (T5)", "t5", "V035_I005"),
        ("od1", "CW r50 τ.35/−.20", "od", "V035_IM020"),
        ("od2", "CW r50 τ.35/−.50", "od", "V035_IM050"),
        ("od3", "Orig. CW τ.25/.05", "od", "V025_I005"),
        ("od4", "Orig. CW τ.25/−.50", "od", "V025_IM050"),
        ("irs1", "CW IRSE τ.35/−.15", "irs", "IRS_IM015"),
        ("irs2", "CW IRSE τ.35/−.30", "irs", "IRS_IM030")]
SEL = sys.argv[3].split(",")
METH = [x for x in METH if x[0] in SEL]
SW = {"od": lambda m: f"{R}/odeep256_p1/swap_{m}.csv", "t5": lambda m: (f"{R}/t5fill256/swap_{m}.csv" if m in ("qwen2509", "klein4b") else f"{R}/t5_v035i005/swap_{m}.csv"), "m256": lambda m: f"{R}/matrix256/{m}.csv", "fx": lambda m: f"{R}/fxlad256_n6/swap_{m}.csv", "dc": lambda m: f"{R}/decoy256_p1/swap_{m}.csv", "irs": lambda m: f"{R}/irs256_p1/swap_{m}.csv"}
PR = {"od": f"{R}/odeep256_p1/prot.csv", "t5": f"{R}/t5_v035i005/prot.csv", "m256": f"{R}/matrix256/prot.csv", "fx": f"{R}/fxlad256_n6/prot.csv", "dc": f"{R}/decoy256_p1/prot.csv", "irs": f"{R}/irs256_p1/prot.csv"}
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
