# -*- coding: utf-8 -*-
"""[1차 선별] 잠재 상한 실험의 스왑 페어 CSV 를 만든다.

pair_id = {sid}__{cond}  (cond: clean | rand065.. | ident065..)
source  = 조건별 소스 PNG (clean 은 1024 원본)
target  = 정본 짝의 1024 타깃.  주의: 짝은 csv/clean_celeba.csv 가 정본이다.
          (정렬 zip 금지 — 역순 짝이 맞다)
"""
import os, csv, sys, json

E    = "/data2/deepfake/exp256"
R    = f"{E}/runs/latent_probe20"
SRC1024 = "/data2/deepfake/face_swap_dataset/source_celeba"
TGT1024 = "/data2/deepfake/face_swap_dataset/target_celeba"
NSHARD = int(sys.argv[1]) if len(sys.argv) > 1 else 2

ids   = [l.strip() for l in open(f"{R}/ids20.txt") if l.strip()]
canon = {r["pair_id"]: os.path.basename(r["target"]) for r in csv.DictReader(open(f"{E}/csv/clean_celeba.csv"))}

conds = ["clean"] + [f"{d}{int(t*100):03d}" for d in ("rand","ident") for t in (0.65,0.50,0.35,0.20)]
rows, missing = [], []
for sid in ids:
    tname = canon.get(sid)
    if tname is None: missing.append(("타깃짝없음", sid)); continue
    tgt = f"{TGT1024}/{tname}"
    if not os.path.exists(tgt): missing.append(("타깃파일없음", tgt)); continue
    for c in conds:
        src = f"{SRC1024}/{sid}.png" if c == "clean" else f"{R}/src/{sid}_{c}.png"
        if not os.path.exists(src): missing.append(("소스없음", src)); continue
        rows.append({"pair_id": f"{sid}__{c}", "source": src, "target": tgt})

if missing:
    print(f"[build] 결손 {len(missing)}건"); [print("   ", *m) for m in missing[:10]]
os.makedirs(f"{R}/csv", exist_ok=True)
for s in range(NSHARD):
    sub = rows[s::NSHARD]
    p = f"{R}/csv/pairs_s{s}.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, ["pair_id","source","target"]); w.writeheader(); w.writerows(sub)
    print(f"[build] {p}  {len(sub)}쌍")
with open(f"{R}/csv/pairs_all.csv","w",newline="") as f:
    w = csv.DictWriter(f, ["pair_id","source","target"]); w.writeheader(); w.writerows(rows)
print(f"[build] 전체 {len(rows)}쌍 = {len(ids)}장 × {len(conds)}조건")
print("[build] 조건:", " ".join(conds))
