# -*- coding: utf-8 -*-
"""FaceShield 표1 형식으로 출력.  사용: make_fs_table.py <tag> [인코더]
열: 모델별 L2↑ / ISM↓ / PSNR↓   (HE 제외)
L2 는 √MSE 로 보고한다 — 해상도에 무관하고 PSNR 과 정합한다.
FaceShield 원 표의 L2 는 ‖δ‖₂/256 이라 해상도에 비례하므로 절대값을 가로질러 비교하면 안 된다.
"""
import csv, sys, math
E = "/data2/deepfake/exp256"
TAG = sys.argv[1]
ENC = sys.argv[2] if len(sys.argv) > 2 else "ArcFace"
D = {(r["cond"], r["model"]): r for r in csv.DictReader(open(f"{E}/results/{TAG}_disrupt.csv"))}
I = {(r["cond"], r["model"]): r for r in csv.DictReader(open(f"{E}/results/{TAG}_identity.csv"))
     if r["encoder"] == ENC}
models = [m for m in ("qwen2509", "qwen2511", "klein4b", "klein9b") if any(k[1] == m for k in D)]
order = ["DF-RAP", "FaceShield e8", "FaceShield e12", "Initiative", "Anti-Forgery",
         "Ours τ0.85/0.75", "Ours τ0.75/0.70", "Ours τ0.70/0.65", "Ours τ0.65/0.65"]
conds = [c for c in order if any(k[0] == c for k in D)]
NAME = {"qwen2509": "Qwen 2509", "qwen2511": "Qwen 2511", "klein4b": "Klein 4B", "klein9b": "Klein 9B"}

print(f"[ISM 인코더: {ENC}]  L2 = √MSE (원본 합성 ↔ 보호본 합성),  ISM = cos(소스 원본, 보호본 합성)\n")
print("| Method | " + " | ".join(f"{NAME[m]} L2↑ | ISM↓ | PSNR↓" for m in models) + " |")
print("|" + "---|" * (1 + 3 * len(models)))
clean = []
for m in models:
    c = I.get(("(clean)", m)) or next((v for k, v in I.items() if k[1] == m and k[0] == "(clean)"), None)
    clean.append(c)
# clean 행: 기존 clean 스왑이 기준이므로 L2=0, PSNR=-, ISM 은 clean ISM
row = "| Clean |"
for m in models:
    ic = next((r["ISM"] for (c0, m0), r in I.items() if m0 == m and c0 == "(clean)"), "–")
    row += f" 0 | {ic} | – |"
print(row)
for c in conds:
    row = f"| {c} |"
    for m in models:
        d, i = D.get((c, m)), I.get((c, m))
        if d and i: row += f" {float(d['L2']):.3f} | {float(i['ISM']):.3f} | {float(d['PSNR']):.2f} |"
        else: row += " – | – | – |"
    print(row)
print("\n참고: FaceShield 원 표 환산값 (‖δ‖₂/256, 출력 1024px 기준 √MSE×6.93)")
for c in conds:
    s = " ".join(f"{NAME[m]} {float(D[(c,m)]['L2'])*6.928:.3f}" for m in models if (c, m) in D)
    print(f"  {c:17s} {s}")
