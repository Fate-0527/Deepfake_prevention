# -*- coding: utf-8 -*-
"""보호본이 각 방어의 설정 예산을 넘지 않는지 확인한다.  사용: check_budget.py [celeba|vgg]
   기준 이미지는 src256 의 PNG (모든 단계가 보는 유일한 원본)."""
import os, sys
import numpy as np
from PIL import Image

E = "/data2/deepfake/exp256"
ds = sys.argv[1] if len(sys.argv) > 1 else "celeba"
ids = [l.strip() for l in open(f"{E}/ids_{ds}.txt") if l.strip()]

# 방어별 설정 예산 (화소 0-255 기준). None = RGB 상한이 정의되지 않는 방법.
#   ours/fs : RGB 화소에 직접 Linf 제약
#   init/dfrap : [-1,1] 스케일 eps=0.05 -> 6.4/255
#   anti : Lab 색공간의 a/b 채널에 제약을 걸어 RGB Linf 는 더 커진다(원 논문 설정 그대로)
BUDGET = {"o800e8": 8, "o800e12": 12, "o200e8": 8, "fs8": 8, "fs12": 12,
          "init": 6.4, "dfrap": 6.4, "anti": None}

print(f"{'조건':8s} {'n':>4s} {'설정':>6s} {'Linf평균':>9s} {'Linf최대':>9s} {'평균|d|':>8s} {'초과':>6s}")
for cond, bud in BUDGET.items():
    d = f"{E}/prot/{ds}/{cond}"
    if not os.path.isdir(d):
        continue
    L, M = [], []
    for i in ids:
        p = f"{d}/{i}.png"
        if not os.path.exists(p):
            continue
        a = np.asarray(Image.open(f"{E}/src256/{ds}/{i}.png").convert("RGB"), np.float32)
        b = np.asarray(Image.open(p).convert("RGB"), np.float32)
        diff = np.abs(a - b)
        L.append(diff.max()); M.append(diff.mean())
    if not L:
        print(f"{cond:8s} {'0':>4s}  (자산 없음)")
        continue
    if bud is None:
        print(f"{cond:8s} {len(L):4d} {'Lab':>6s} {np.mean(L):9.1f} {np.max(L):9.0f} {np.mean(M):8.2f} {'-':>6s}")
        continue
    over = sum(1 for x in L if x > bud + 0.5)
    flag = "OK" if over == 0 else f"{over}장"
    print(f"{cond:8s} {len(L):4d} {bud:6.1f} {np.mean(L):9.1f} {np.max(L):9.0f} {np.mean(M):8.2f} {flag:>6s}")
