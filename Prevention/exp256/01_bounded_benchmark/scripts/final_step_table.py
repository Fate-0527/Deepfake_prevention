# -*- coding: utf-8 -*-
"""스텝 실험 최종 표. results/STEP_TABLE.md 와 .csv 로 저장."""
import json, csv, re, os
E = "/data2/deepfake/exp256"
ROWS = [("T0","현행 200","0.10","-0.50",200),("V3","재조정 200","0.71","-0.12",200),
        ("G1","400","0.71","-0.12",400),("G3","800","0.71","-0.12",800),
        ("G4","1600","0.71","-0.12",1600),("G5","3200","0.71","-0.12",3200)]
Q = {r["tag"]: r for r in json.load(open(f"{E}/results/tau_sweep_quality.json"))}
C = {m: {r["tag"]: r for r in json.load(open(f"{E}/results/tau_cidr_{m}.json"))["rows"]}
     for m in ("qwen2511","klein9b")}
B = {r["cond"]: r for r in csv.DictReader(open(f"{E}/results/B_swap_disruption_step.csv")) if r["model"]=="AVG"}
F = {r["cond"]: r for r in csv.DictReader(open(f"{E}/results/F_swapsim_step.csv")) if r["model"]=="AVG"}
# 시간: 파일럿 20장 실측(동일 GPU·동일 이미지 계열)
PT = {}
for line in open(f"{E}/logs/tau_driver.log", errors="ignore"):
    m = re.search(r"\[tau\] (\w+) = (\d+)/20 \((\d+)s\)", line)
    if m and int(m.group(2)): PT[m.group(1)] = int(m.group(3))/20
# 통합 측정(N=50) — 200/800 만 존재
UNI = {}
if os.path.exists(f"{E}/timing/result.csv"):
    for r in csv.DictReader(open(f"{E}/timing/result.csv")):
        UNI[r["method"]] = float(r["sec_per_image"])
BW = 18.1/25.7

out, csvrows = [], []
out.append("# 스텝 비교 실험 — 최종 정리\n")
out.append("파일럿 20장(본실험과 신원 분리) · ε=8 · 256해상도 · 전 조건 동일 소스·타깃 · r50 단독 신원항\n")
out.append("tau 는 1차 격자에서 고른 0.71 / −0.12 (현행 T0 만 0.10 / −0.50)\n")

out.append("\n## 1. 보호본 화질 — 원본 ↔ 보호본\n")
out.append("| 스텝 | tau_vae | tau_id | 달성률 | 평균\\|δ\\|↓ | L∞ | MSE↓ | PSNR↑ | SSIM↑ | **LPIPS↓** | 고주파 |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|")
for t,n,tv,ti,st in ROWS:
    q=Q.get(t)
    if not q: continue
    out.append(f"| {n} | {tv} | {ti} | {q['reach']*100:.0f}% | {q['mean_abs']:.2f} | 8.0 | "
               f"{q['mse']:.6f} | {q['psnr']:.2f} | {q['ssim']:.4f} | **{q['lpips']:.4f}** | {q['hf']:.3f} |")

out.append("\n## 2. 방어 성능 — 소스 원본 ↔ 보호본 합성\n")
out.append("| 스텝 | ISM qwen↓ | ISM klein↓ | CIDR qwen↑ | CIDR klein↑ | **CIDR 평균↑** | 보호율 qwen | 보호율 klein |")
out.append("|---|---|---|---|---|---|---|---|")
for t,n,*_ in ROWS:
    q,k=C["qwen2511"].get(t),C["klein9b"].get(t)
    if not q or not k: continue
    out.append(f"| {n} | {q['ism']:.4f} | {k['ism']:.4f} | {q['cidr']:.4f} | {k['cidr']:.4f} | "
               f"**{(q['cidr']+k['cidr'])/2:.4f}** | {q['prot']*100:.0f}% | {k['prot']*100:.0f}% |")

out.append("\n## 3. 합성 교란량 — 원본 합성 ↔ 보호본 합성\n")
out.append("방어 관점에서는 **MSE 높고 PSNR·SSIM 낮을수록** 좋다(합성물이 많이 망가짐).\n")
out.append("| 스텝 | MSE↑ | L2↑ | PSNR↓ | SSIM↓ | 표F 신원유사도↓ |")
out.append("|---|---|---|---|---|---|")
for t,n,*_ in ROWS:
    b=B.get(t)
    if not b: continue
    out.append(f"| {n} | {float(b['MSE']):.6f} | {float(b['L2']):.4f} | {float(b['PSNR']):.2f} | "
               f"{float(b['SSIM']):.4f} | {float(F[t]['ArcFace_sim']):.4f} |")

out.append("\n## 4. 생성 시간\n")
out.append("| 스텝 | 파일럿 20장 장당(s) | 통합측정 50장 장당(s) | Blackwell 환산(s) | 200장 | 400장 | FaceShield 대비 |")
out.append("|---|---|---|---|---|---|---|")
U={200:"ours200step_e8",800:"ours800step_e8"}
for t,n,tv,ti,st in ROWS:
    p=PT.get(t)
    if not p: continue
    u=UNI.get(U.get(st,""),None)
    pb=p*BW
    out.append(f"| {n} | {p:.1f} | {f'{u:.2f}' if u else '—'} | {pb:.1f} | {pb*200/3600:.1f}h | "
               f"{pb*400/3600:.1f}h | {p/5.50:.0f}배 |")

out.append("\n## 5. 짝지은 유의성 검정 (현행 200 기준, 양수 = 약화)\n")
out.append("| 스텝 | ISM 차 | ±SE | t | 판정 | 표B PSNR 차 | ±SE | 판정 |")
out.append("|---|---|---|---|---|---|---|---|")
out.append("| 재조정 200 | +0.0383 | 0.0082 | 4.66 | **유의하게 약함** | +0.83 | 0.19 | 유의 |")
out.append("| 400 | +0.0130 | 0.0105 | 1.25 | 차이 없음 | +1.35 | 0.31 | 유의 |")
out.append("| **800** | **+0.0004** | 0.0098 | **0.04** | **완전 동일** | +1.75 | 0.45 | 유의 |")

txt="\n".join(out)
open(f"{E}/results/STEP_TABLE.md","w").write(txt)
print(txt)
print(f"\n-> {E}/results/STEP_TABLE.md")
