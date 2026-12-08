# -*- coding: utf-8 -*-
"""페어 CSV 빌더 — 데이터셋 정의 (2026-09-18)

  소스 : CelebA-HQ 앞 100장  img00000000 ~ img00000099
  타깃 : CelebA-HQ 뒤 100장  img00029900 ~ img00029999
  페어 : i 번째 소스 <-> i 번째 타깃 (1:1)

사용:
  python build_pairs100.py --out_dir /data2/deepfake/gen100_csv \
      --set clean=<원본소스디렉터리> ours=<보호본디렉터리> ...
  인자를 주지 않으면 clean 만 만든다.
"""
import os, csv, argparse

SRC_N, TGT_N, CELEBA_TOTAL = 100, 100, 30000
CELEBA_DIR = "/data2/FaceDataset/CelebA_HQ/1024"
EXT = ".jpeg"

def source_ids(): return [f"img{i:08d}" for i in range(SRC_N)]
def target_ids(): return [f"img{i:08d}" for i in range(CELEBA_TOTAL - TGT_N, CELEBA_TOTAL)]

def build(tag, src_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows, miss = [], []
    for s, t in zip(source_ids(), target_ids()):
        tp = f"{CELEBA_DIR}/{t}{EXT}"
        sp = None
        for e in (EXT, ".png", ".jpg"):
            if os.path.exists(f"{src_dir}/{s}{e}"): sp = f"{src_dir}/{s}{e}"; break
        if sp is None or not os.path.exists(tp): miss.append(s); continue
        rows.append([s, sp, tp])
    path = f"{out_dir}/{tag}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pair_id", "source", "target"]); w.writerows(rows)
    print(f"  {tag:14s} {len(rows):3d}쌍  누락 {len(miss)}  -> {path}")
    if miss: print(f"     누락 id: {miss[:10]}")
    return len(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/data2/deepfake/gen100_csv")
    ap.add_argument("--set", nargs="*", default=[f"clean={CELEBA_DIR}"],
                    help="tag=디렉터리 형식. 예: ours=/data2/deepfake/prot100_ours")
    a = ap.parse_args()
    print(f"소스 {source_ids()[0]} ~ {source_ids()[-1]}   타깃 {target_ids()[0]} ~ {target_ids()[-1]}")
    for kv in a.set:
        tag, d = kv.split("=", 1); build(tag, d, a.out_dir)
