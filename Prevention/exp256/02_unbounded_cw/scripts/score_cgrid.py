# -*- coding: utf-8 -*-
"""c 격자 집계 — 절벽 위치와 시드 간 일관성을 본다.

각 c 에 대해 시드 3개의 viol / s_id / Linf / PSNR 을 나란히 찍는다.
feasible(viol<=1e-6) 여부가 시드마다 갈리면 그 c 는 경계 위에 있다는 뜻이다.
"""
import os, json, glob, re, sys

E = "/data2/deepfake/exp256"
CG = f"{E}/one/cg"
sid = open(f"{E}/one/id_flat.txt").read().strip()

rows = {}
for d in sorted(glob.glob(f"{CG}/s*_c*")):
    m = re.match(r"s(\d+)_c([\d.]+)$", os.path.basename(d))
    if not m:
        continue
    seed, c = int(m.group(1)), float(m.group(2))
    p = f"{d}/{sid}.json"
    if not os.path.exists(p):
        continue
    rows.setdefault(c, {})[seed] = json.load(open(p))

seeds = sorted({s for v in rows.values() for s in v})
print(f"이미지 {sid}   시드 {seeds}   조건 {len(rows)}개\n")
hdr = f"{'c':>6s} | " + " | ".join(
    f"{'s'+str(s):^34s}" for s in seeds) + " |  feasible"
print(hdr)
print(f"{'':>6s} | " + " | ".join(
    f"{'viol':>7s} {'s_id':>7s} {'L∞':>4s} {'PSNR':>6s}  " for s in seeds) + "|")
print("-" * len(hdr))

summary = []
for c in sorted(rows):
    cells, nfeas = [], 0
    for s in seeds:
        d = rows[c].get(s)
        if d is None:
            cells.append(f"{'—':>7s} {'—':>7s} {'—':>4s} {'—':>6s}  ")
            continue
        feas = d["viol"] <= 1e-6
        nfeas += feas
        cells.append(f"{d['viol']:7.4f} {d['s_id']:+7.3f} {d['Linf']:4.0f} "
                     f"{d['PSNR']:6.2f}  ")
    n = len([s for s in seeds if rows[c].get(s)])
    print(f"{c:6.0f} | " + " | ".join(cells) + f"|  {nfeas}/{n}")
    if nfeas:
        ps = [rows[c][s]["PSNR"] for s in seeds
              if rows[c].get(s) and rows[c][s]["viol"] <= 1e-6]
        li = [rows[c][s]["Linf"] for s in seeds
              if rows[c].get(s) and rows[c][s]["viol"] <= 1e-6]
        summary.append((c, nfeas, n, sum(ps) / len(ps), sum(li) / len(li)))

print("\n=== feasible 조건만: c 가 낮을수록 화질이 좋아야 한다 ===")
print(f"{'c':>6s} {'feas':>6s} {'PSNR평균':>9s} {'L∞평균':>8s}")
for c, nf, n, ps, li in summary:
    print(f"{c:6.0f} {nf:3d}/{n:<2d} {ps:9.2f} {li:8.1f}")

if summary:
    best = min(summary, key=lambda r: r[0])
    print(f"\n최소 feasible c = {best[0]:.0f}  (시드 {best[1]}/{best[2]} 충족, "
          f"PSNR {best[3]:.2f}, L∞ {best[4]:.1f})")
    bq = max(summary, key=lambda r: r[3])
    print(f"최고 화질 feasible = c {bq[0]:.0f}  PSNR {bq[3]:.2f}  L∞ {bq[4]:.1f}")
else:
    print("\nfeasible 조건 없음")
