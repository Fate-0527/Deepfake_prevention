# -*- coding: utf-8 -*-
"""스텝 비교(200~3200) 전체 지표.  사용: score_step.py [--no-fid]

score_all.py 의 지표 정의(표 A/B/C/D/F)를 그대로 쓰고 경로만 파일럿으로 바꾼다.
같은 함수를 쓰므로 본실험 표와 정의가 어긋날 일이 없다.
"""
import os, sys, re, json, glob
sys.path.insert(0, "/data2/deepfake/exp256")
sys.argv = ["score_step", "celeba"] + [a for a in sys.argv[1:] if a.startswith("--")]
import score_all as S
import numpy as np

E = S.E
# 스텝 계열: T0 는 현행(tau 미달성), 나머지는 tau 재조정 후 스텝만 변화
STEPS = [("T0", "현행 200", 200), ("V3", "재조정 200", 200), ("G1", "400", 400),
         ("G3", "800", 800), ("G4", "1600", 1600), ("G5", "3200", 3200)]
S.CONDS = [t for t, _, _ in STEPS]
S.NAME = {t: n for t, n, _ in STEPS}
S.MODELS = ["qwen2511", "klein9b"]
S.ids = [l.strip() for l in open(f"{E}/pilot/ids_pilot.txt") if l.strip()]
S.DS = "step"
S.src_path = lambda i: f"{E}/pilot/src256/{i}.png"
S.prot_path = lambda c, i: f"{E}/tau/{c}/{i}.png"
S.swap_path = lambda c, m, i: f"{E}/tau_swaps/{m}/{c}/{i}.png"

S.table_A()
S.table_B()
S.table_CD()

# --- 생성 시간 (표 E 대응). 파일럿 로그에서 읽어 Blackwell 로 환산한다.
print(f"\n=== E. 보호본 생성 시간 (파일럿 20장) ===")
RE = re.compile(r"\[tau\] (\w+) = (\d+)/20 \((\d+)s\)")
rec = {}
for line in open(f"{E}/logs/tau_driver.log", errors="ignore"):
    m = RE.search(line)
    if m and int(m.group(2)):
        rec[m.group(1)] = int(m.group(3))
BW = 18.1 / 25.7     # 본실험 실측(200스텝 200장 3621s)과 로컬 25.7s/장의 비
print(f"{'조건':12s} {'스텝':>5s} {'20장(s)':>8s} {'장당 로컬':>9s} {'장당 BW':>8s} {'200장':>7s} {'400장':>7s}")
rows = []
for t, n, st in STEPS:
    if t not in rec:
        continue
    sec = rec[t]; pl = sec / 20; pb = pl * BW
    rows.append([t, n, st, sec, f"{pl:.1f}", f"{pb:.1f}", f"{pb*200/3600:.1f}", f"{pb*400/3600:.1f}"])
    print(f"{n:12s} {st:5d} {sec:8d} {pl:8.1f}s {pb:7.1f}s {pb*200/3600:6.1f}h {pb*400/3600:6.1f}h")
S.write_csv("E_step_time", ["tag", "name", "steps", "sec_20", "sec_img_local",
                            "sec_img_bw", "hour_200", "hour_400"], rows)
print("  로컬 = A6000 GPU1 실측, BW = Blackwell 환산(1.42배 빠름). 비교군 FaceShield 는 5.2s/장(30회).")
