# -*- coding: utf-8 -*-
"""논문용 통합 표.  사용: make_main_table.py <tag> [인코더]

한 표에 두 기준을 함께 싣는다.
  원본 합성 ↔ 보호본 합성 : L2↑  PSNR↓  SSIM↓  LPIPS↑   (방어가 합성을 얼마나 바꿨나)
  소스 원본 ↔ 보호본 합성 : ISM↓  CIDR↑                  (소스 신원이 얼마나 전이됐나)
L2 = √MSE (해상도 무관, PSNR 과 정합). FaceShield 원 표의 L2(‖δ‖₂/256)와는 다른 양이다.
"""
import csv, json, os, sys
E = "/data2/deepfake/exp256"
TAG = sys.argv[1]
ENC = sys.argv[2] if len(sys.argv) > 2 else "ArcFace"
D = {(r["cond"], r["model"]): r for r in csv.DictReader(open(f"{E}/results/{TAG}_disrupt.csv"))}
I = {(r["cond"], r["model"]): r for r in csv.DictReader(open(f"{E}/results/{TAG}_identity.csv"))
     if r["encoder"] == ENC}
NAME = {"qwen2509": "Qwen 2509", "qwen2511": "Qwen 2511", "klein4b": "Klein 4B", "klein9b": "Klein 9B"}
models = [m for m in ("qwen2509", "qwen2511", "klein4b", "klein9b") if any(k[1] == m for k in D)]
order = ["DF-RAP", "FaceShield e8", "FaceShield e12", "Initiative", "Anti-Forgery",
         "Ours τ0.85/0.75", "Ours τ0.75/0.70", "Ours τ0.70/0.65", "Ours τ0.65/0.65"]
conds = [c for c in order if any(k[0] == c for k in D)]

print(f"ISM 인코더: {ENC}\n")
for m in models + (["AVG"] if len(models) > 1 else []):
    label = NAME.get(m, "4모델 평균")
    ic = I.get(("(clean)", m), {}).get("ISM")
    if not ic and m != "AVG":                      # 구 CSV 호환: 스왑 채점 json 에서 보충
        jp = f"{E}/runs/confirm20/swaps/{m}/cidr_main.json"
        if os.path.exists(jp):
            j = json.load(open(jp))
            if ENC in j: ic = f"{j[ENC]['clean']:.4f}"
    ic = ic or "–"
    print(f"### {label}" + (f"   (clean ISM {ic})" if m != "AVG" else ""))
    print("| Method | L2↑ | PSNR↓ | SSIM↓ | LPIPS↑ | ISM↓ | CIDR↑ |")
    print("|---|---|---|---|---|---|---|")
    if m != "AVG":
        print(f"| Clean | 0 | – | 1.0000 | 0 | {ic} | 0 |")
    for c in conds:
        d, i = D.get((c, m)), I.get((c, m))
        if not (d and i):
            print(f"| {c} | – | – | – | – | – | – |"); continue
        print(f"| {c} | {float(d['L2']):.4f} | {float(d['PSNR']):.2f} | {float(d['SSIM']):.4f} | "
              f"{float(d['LPIPS']):.4f} | {float(i['ISM']):.4f} | {float(i['CIDR']):.4f} |")
    print()
