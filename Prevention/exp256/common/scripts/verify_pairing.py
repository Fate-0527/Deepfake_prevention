# -*- coding: utf-8 -*-
"""스왑 결과가 설계 페어링을 따랐는지 검증.  사용: verify_pairing.py <cond> <model> [n]

합성물은 타깃의 배경·몸을 유지하므로, 테두리(배경) 영역이 설계상의 타깃과
가장 가까워야 한다. 다른 대응(파일명 정렬 zip)과 비교해 어느 쪽이 가까운지 센다.
불일치면 종료 코드 1 을 반환해 파이프라인을 멈춘다.
"""
import csv, os, sys
import numpy as np
from PIL import Image

E = "/data2/deepfake/exp256"
cond, model = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 30
d = f"{E}/swaps/celeba/{cond}/{model}"
ids = [l.strip() for l in open(f"{E}/ids_celeba.txt") if l.strip()]
tg = sorted(f for f in os.listdir(f"{E}/tgt256/celeba") if f.endswith(".png"))
DESIGN = {r["pair_id"]: os.path.basename(r["target"])
          for r in csv.DictReader(open(f"{E}/csv/clean_celeba.csv"))}
OTHER = dict(zip(sorted(ids), tg))          # 파일명 정렬 zip (설계 아님)

def L(p):
    return np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR), np.float32) / 255.
m = np.ones((256, 256), bool); m[48:208, 48:208] = False     # 테두리만
bg = lambda a, b: float(((a[m] - b[m]) ** 2).mean())

A, B, ok, n = [], [], 0, 0
for i in ids[:N]:
    p = f"{d}/{i}.png"
    if not os.path.exists(p):
        continue
    s = L(p)
    a = bg(s, L(f"{E}/tgt256/celeba/{DESIGN[i]}"))
    b = bg(s, L(f"{E}/tgt256/celeba/{OTHER[i]}"))
    A.append(a); B.append(b); ok += (a < b); n += 1
if n == 0:
    print(f"[검증] {cond}/{model}: 산출물 없음", flush=True); sys.exit(1)
ra, rb = float(np.mean(A)), float(np.mean(B))
good = ra < rb * 0.75 and ok >= n * 0.8
print(f"[검증] {cond}/{model}: 설계 배경MSE {ra:.5f} vs 타대응 {rb:.5f} "
      f"({rb/max(ra,1e-9):.2f}배), 설계 일치 {ok}/{n} -> {'정상' if good else '불일치!'}", flush=True)
sys.exit(0 if good else 1)
