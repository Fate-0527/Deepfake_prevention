# -*- coding: utf-8 -*-
"""tau 재선정용 파일럿 세트 20쌍을 만든다.

본실험 200쌍과 **신원 수준에서 완전히 분리**한다. 이미지만 달라서는 부족하다 —
같은 인물이 양쪽에 들어가면 tau 를 테스트 인물로 고른 셈이 되기 때문이다.

본실험과 동일한 조건을 맞춘다:
  - 원본 풀   : CelebA-HQ 1024 (30,000장)
  - 필터      : 검출 점수 >= 0.60, 추정 나이 >= 21 (본실험 최솟값 21 에 맞춤)
  - 신원 고유 : 40슬롯 전부 서로 다르고, 본실험 400슬롯의 신원과도 겹치지 않음
  - 256 저장  : PIL bilinear (exp256/src256 과 화소 단위로 동일한 방식임을 확인)
"""
import os, csv, random, sys
import numpy as np
from PIL import Image
import cv2
from insightface.app import FaceAnalysis

POOL = "/data2/FaceDataset/CelebA_HQ"
E = "/data2/deepfake/exp256"
OUT = f"{E}/pilot"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
N = 20
SEED = 20260930

for d in ("src1024", "tgt1024", "src256", "tgt256"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)

# ---- CelebA-HQ 인덱스 -> 원본 파일 -> 신원 id
orig_of = {}
with open(f"{POOL}/CelebA-HQ-to-CelebA-mapping.txt") as f:
    next(f)
    for line in f:
        p = line.split()
        if len(p) >= 3:
            orig_of[int(p[0])] = p[2]
ident_of_orig = {}
for line in open(f"{POOL}/identity_CelebA.txt"):
    p = line.split()
    if len(p) == 2:
        ident_of_orig[p[0]] = int(p[1])

def identity(hq_idx):
    o = orig_of.get(hq_idx)
    return ident_of_orig.get(o) if o else None

# ---- 본실험이 쓴 신원·이미지 제외
used_ident, used_img = set(), set()
for r in csv.DictReader(open("/data2/deepfake/face_swap_dataset/meta/manifest_celeba.csv")):
    used_ident.add(int(r["identity"])); used_img.add(r["orig_id"])
print(f"본실험 사용: 이미지 {len(used_img)}장, 신원 {len(used_ident)}개", flush=True)

cands = []
for i in range(30000):
    sid = f"img{i:08d}"
    if sid in used_img:
        continue
    idt = identity(i)
    if idt is None or idt in used_ident:
        continue
    cands.append((sid, idt))
random.Random(SEED).shuffle(cands)
print(f"후보 {len(cands)}장 (신원 분리 후)", flush=True)

app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))

picked, seen_ident = [], set()
for sid, idt in cands:
    if len(picked) >= 2 * N:
        break
    if idt in seen_ident:
        continue
    p = f"{POOL}/1024/{sid}.jpeg"
    if not os.path.exists(p):
        continue
    im = cv2.imread(p)
    fs = app.get(im)
    if len(fs) != 1:                     # 얼굴이 정확히 하나인 사진만
        continue
    f0 = fs[0]
    if float(f0.det_score) < 0.60 or int(f0.age) < 21:
        continue
    picked.append((sid, idt, float(f0.det_score), int(f0.age)))
    seen_ident.add(idt)
    print(f"  [{len(picked):2d}/40] {sid} 신원 {idt} det {f0.det_score:.3f} 나이 {f0.age}", flush=True)

if len(picked) < 2 * N:
    raise SystemExit(f"후보 부족: {len(picked)}/{2*N}")

srcs, tgts = picked[:N], picked[N:]
rows = []
with open(f"{OUT}/ids_pilot.txt", "w") as f:
    for sid, _, _, _ in srcs:
        f.write(sid + "\n")

for role, group, d1024, d256 in (("source", srcs, "src1024", "src256"),
                                 ("target", tgts, "tgt1024", "tgt256")):
    for k, (sid, idt, det, age) in enumerate(group):
        img = Image.open(f"{POOL}/1024/{sid}.jpeg").convert("RGB")
        img.save(f"{OUT}/{d1024}/{sid}.png")
        img.resize((256, 256), Image.BILINEAR).save(f"{OUT}/{d256}/{sid}.png")
        rows.append([f"{role}_{k:03d}", role, sid, idt, age, f"{det:.3f}"])

with open(f"{OUT}/manifest_pilot.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slot", "role", "orig_id", "identity", "age", "det_score"])
    w.writerows(rows)

# 1:1 대응 CSV (소스 k <-> 타깃 k)
with open(f"{OUT}/pairs_pilot.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair_id", "source", "target"])
    for (s, _, _, _), (t, _, _, _) in zip(srcs, tgts):
        w.writerow([s, f"{OUT}/src256/{s}.png", f"{OUT}/tgt256/{t}.png"])

print(f"\n완료: 소스 {len(srcs)} / 타깃 {len(tgts)}")
print(f"  신원 중복 없음: {len(seen_ident) == 2*N}")
print(f"  본실험 신원과 교집합: {len(seen_ident & used_ident)}개 (0 이어야 함)")
print(f"  -> {OUT}")
