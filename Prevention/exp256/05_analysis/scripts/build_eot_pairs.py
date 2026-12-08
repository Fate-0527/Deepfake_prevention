# -*- coding: utf-8 -*-
"""EOT 절제 스왑 페어 CSV.  pair_id={sid}__{tag}, 타깃은 정본 csv/clean_celeba.csv(역순 짝)."""
import os, csv
E="/data2/deepfake/exp256"; R=f"{E}/runs/eot_ablate"
ids=[l.strip() for l in open(f"{R}/ids_main.txt") if l.strip()]
canon={r["pair_id"]:r["target"] for r in csv.DictReader(open(f"{E}/csv/clean_celeba.csv"))}
TAGS=["A_k1","B_k4m25","D_k4m10"]
rows,miss=[],[]
for sid in ids:
    t=canon.get(sid)
    if not t or not os.path.exists(t): miss.append(("타깃",sid)); continue
    for tg in TAGS:
        s=f"{R}/out/main/{tg}/{sid}.png"
        if not os.path.exists(s): miss.append(("소스",s)); continue
        rows.append({"pair_id":f"{sid}__{tg}","source":s,"target":t})
if miss: print(f"결손 {len(miss)}건"); [print("  ",*m) for m in miss[:5]]
os.makedirs(f"{R}/csv",exist_ok=True)
with open(f"{R}/csv/pairs_all.csv","w",newline="") as f:
    w=csv.DictWriter(f,["pair_id","source","target"]); w.writeheader(); w.writerows(rows)
print(f"{R}/csv/pairs_all.csv  {len(rows)}쌍 = {len(ids)}장 x {len(TAGS)}칸")
# Blackwell 용 (소스/타깃을 pool 로 복사해 보냄)
RB="/tmp/eotabl"
out=[{"pair_id":r["pair_id"],
      "source":f"{RB}/src/{os.path.basename(os.path.dirname(r['source']))}__{os.path.basename(r['source'])}",
      "target":f"{RB}/pool{r['target']}"} for r in rows]
with open(f"{R}/csv/pairs_bw.csv","w",newline="") as f:
    w=csv.DictWriter(f,["pair_id","source","target"]); w.writeheader(); w.writerows(out)
print(f"{R}/csv/pairs_bw.csv   {len(out)}쌍")
with open(f"{R}/csv/sendlist.txt","w") as f:
    f.write("\n".join(sorted({r["target"] for r in rows}))+"\n")
