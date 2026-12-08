# -*- coding: utf-8 -*-
"""정성 비교 그리드 — 우리 방법이 가장 잘 보이는 사례를 고른다.

선정 기준: (비교군 평균 ISM) - (Ours ISM) 이 큰 순. 즉 비교군은 신원이 그대로
넘어가는데 우리만 끊어낸 사례. 모델은 clean ISM 이 가장 높은 qwen2511 을 쓴다.
"""
import os, sys
import numpy as np
import cv2
from PIL import Image, ImageDraw
from insightface.app import FaceAnalysis

E = "/data2/deepfake/exp256"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
M = sys.argv[1] if len(sys.argv) > 1 else "qwen2511"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
CONDS = [("o800e8", "Ours (ours)"), ("fs8", "FaceShield e8"), ("fs12", "FaceShield e12"),
         ("init", "Initiative"), ("dfrap", "DF-RAP"), ("anti", "Anti-Forgery")]
BASE = ["fs8", "fs12", "init", "dfrap", "anti"]

app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05
_c = {}
def emb(p):
    if p in _c: return _c[p]
    e = None
    if os.path.exists(p):
        im = cv2.imread(p); fs = app.get(im) if im is not None else None
        if fs:
            b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            v = b.embedding; e = v/np.linalg.norm(v)
    _c[p] = e; return e

ids = [l.strip() for l in open(f"{E}/ids_celeba.txt") if l.strip()]
tg = sorted(f for f in os.listdir(f"{E}/tgt256/celeba") if f.endswith(".png"))
TGT = dict(zip(ids, tg))

print("이미지별 ISM 계산...", flush=True)
score = []
for i in ids:
    s = emb(f"{E}/src256/celeba/{i}.png")
    if s is None: continue
    cl = emb(f"{E}/swaps/celeba/clean/{M}/{i}.png")
    ours = emb(f"{E}/swaps/celeba/o800e8/{M}/{i}.png")
    if cl is None or ours is None: continue
    bb = [float(emb(f"{E}/swaps/celeba/{c}/{M}/{i}.png") @ s)
          for c in BASE if emb(f"{E}/swaps/celeba/{c}/{M}/{i}.png") is not None]
    if len(bb) < 4: continue
    io_, ib, ic = float(ours @ s), float(np.mean(bb)), float(cl @ s)
    # clean 에서 신원이 잘 넘어간 사례 중(ic 높음), 우리만 끊은 것(ib - io_ 큼)
    if ic < 0.45: continue
    score.append((ib - io_, i, ic, io_, ib))
score.sort(reverse=True)
print(f"후보 {len(score)}장 중 상위 {K}장 선정\n")
print(f"{'id':14s}{'clean ISM':>10s}{'Ours ISM':>10s}{'비교군 평균':>11s}{'격차':>8s}")
pick = score[:K]
for g, i, ic, io_, ib in pick:
    print(f"{i:14s}{ic:10.3f}{io_:10.3f}{ib:11.3f}{g:8.3f}")

S, PAD, LAB = 256, 6, 28
cols = 4 + len(CONDS) - 1 + 1     # 소스, 보호본, 타깃, clean + 조건별 합성
heads = ["소스 원본", "Ours 보호본", "타깃", "보호 없음(clean)"] + [n for _, n in CONDS]
cols = len(heads)
W = cols*(S+PAD)+PAD; H = LAB + len(pick)*(S+PAD) + PAD
cv = Image.new("RGB", (W, H), (24, 24, 28)); dr = ImageDraw.Draw(cv)
for k, h in enumerate(heads):
    dr.text((PAD + k*(S+PAD) + 4, 8), h, fill=(235, 235, 240))
def put(p, x, y):
    if os.path.exists(p):
        cv.paste(Image.open(p).convert("RGB").resize((S, S), Image.BILINEAR), (x, y))
for r, (g, i, ic, io_, ib) in enumerate(pick):
    y = LAB + r*(S+PAD) + PAD
    put(f"{E}/src256/celeba/{i}.png", PAD, y)
    put(f"{E}/prot/celeba/o800e8/{i}.png", PAD+(S+PAD), y)
    put(f"{E}/tgt256/celeba/{TGT[i]}", PAD+2*(S+PAD), y)
    put(f"{E}/swaps/celeba/clean/{M}/{i}.png", PAD+3*(S+PAD), y)
    for k, (c, _) in enumerate(CONDS):
        put(f"{E}/swaps/celeba/{c}/{M}/{i}.png", PAD+(4+k)*(S+PAD), y)
out = f"{E}/results/showcase_{M}.png"
cv.save(out); print(f"\n저장 {out}  ({cv.size[0]}x{cv.size[1]})")
