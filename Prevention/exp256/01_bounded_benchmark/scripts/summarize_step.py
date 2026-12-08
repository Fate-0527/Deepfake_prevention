# -*- coding: utf-8 -*-
"""스텝 비교 최종 정리 — 화질·방어·시간을 한 표로.  사용: summarize_step.py"""
import os, json, csv, glob, re
import numpy as np

E = "/data2/deepfake/exp256"
ORDER = [("T0","현행 200",200),("V3","재조정 200",200),("G1","400",400),("G3","800",800),
         ("G4","1600",1600),("G5","3200",3200),
         ("FS8","[기준] FaceShield e8",None),("FS12","[기준] FaceShield e12",None),
         ("INIT","[기준] Initiative",None),("ANTI","[기준] Anti-Forgery",None),
         ("DFRAP","[기준] DF-RAP",None)]
Q = {r["tag"]: r for r in json.load(open(f"{E}/results/tau_sweep_quality.json"))}
C = {m: {r["tag"]: r for r in json.load(open(f"{E}/results/tau_cidr_{m}.json"))["rows"]}
     for m in ("qwen2511", "klein9b")}
CLEAN = {m: json.load(open(f"{E}/results/tau_cidr_{m}.json"))["ism_clean"] for m in C}

# 생성 시간
T = {}
for line in open(f"{E}/logs/tau_driver.log", errors="ignore"):
    m = re.search(r"\[tau\] (\w+) = (\d+)/20 \((\d+)s\)", line)
    if m and int(m.group(2)):
        T[m.group(1)] = int(m.group(3))
for line in open(f"{E}/logs/pilot_base_driver.log", errors="ignore"):
    m = re.search(r"\[base\] (\w+) = (\d+)/20 \((\d+)s\)", line)
    if m and int(m.group(2)):
        T[{"init":"INIT","anti":"ANTI","dfrap":"DFRAP"}.get(m.group(1), m.group(1))] = int(m.group(3))
BW = 18.1 / 25.7

print("=" * 100)
print("스텝 비교 — 파일럿 20장(신원 분리), eps=8, 256해상도, 동일 소스·타깃")
print("=" * 100)
print(f"{'조건':22s}|{'평균|d|':>7s}{'PSNR':>7s}{'SSIM':>7s}{'LPIPS':>7s}"
      f"|{'CIDR q':>7s}{'CIDR k':>7s}{'평균':>7s}|{'표B PSNR':>9s}{'표F':>6s}|{'장당(s)':>8s}")
print("-" * 100)
B = {}
for r in csv.DictReader(open(f"{E}/results/B_swap_disruption_step.csv")):
    if r["model"] == "AVG":
        B[r["cond"]] = float(r["PSNR"])
F = {}
for r in csv.DictReader(open(f"{E}/results/F_swapsim_step.csv")):
    if r["model"] == "AVG":
        F[r["cond"]] = float(r["ArcFace_sim"])

for tag, name, st in ORDER:
    q = Q.get(tag)
    if q is None:
        continue
    cq = C["qwen2511"].get(tag, {}).get("cidr")
    ck = C["klein9b"].get(tag, {}).get("cidr")
    av = (cq + ck) / 2 if cq is not None and ck is not None else None
    sec = T.get(tag)
    f = lambda v, w, p: (f"{v:{w}.{p}f}" if v is not None else f"{'-':>{w}}")
    print(f"{name:22s}|{q['mean_abs']:7.2f}{q['psnr']:7.2f}{q['ssim']:7.4f}"
          f"{q['lpips']:7.4f}"
          f"|{f(cq,7,4)}{f(ck,7,4)}{f(av,7,4)}"
          f"|{f(B.get(tag),9,2)}{f(F.get(tag),6,3)}|{f(sec/20 if sec else None,8,1)}")
print("-" * 100)
print(f"clean ISM: qwen2511 {CLEAN['qwen2511']:.4f} / klein9b {CLEAN['klein9b']:.4f}")
print("CIDR·장당시간 ↑좋음/↓좋음 주의: CIDR↑, 표B PSNR↓(합성 교란 큼=좋음), 표F↓, LPIPS↓, 장당시간↓")
