# -*- coding: utf-8 -*-
"""CelebA-HQ 검증/테스트 분할 확정 (2026-11-15 사용자 정의).

  검증셋 val50  = τ 실험에 쓴 50쌍 (val/ids50.txt · val/pairs50.csv, 정본 200쌍의 앞 50쌍)
  테스트셋 test200 = 검증셋을 제외하고, 검증셋과 같은 신원이 없게 고른 200쌍
              = eval200(csv/clean_celeba_eval200.csv: 정본 − val50 − 같은 인물 2쌍 + 보충 52쌍)
                에서 결함 표본 img00000070 쌍(소스 얼굴 아래 절반이 회색 — CelebA-HQ 원본 결함)을
                같은 규칙의 다음 쌍 img00000296 ↔ img00029728 로 같은 자리(k=16)에서 교체.

하는 일 (기존 파일은 덮어쓰지 않는다 — 있으면 중단):
  1) 교체 쌍의 256 이미지를 src256/tgt256 에 저장 (PIL bilinear, 기존 256 과 같은 방식)
  2) split_celeba/{val,test}/{source,target}/*.png 사본 + pairs.csv · manifest.csv · ids.txt
  3) 파이프라인 호환 CSV: csv/clean_celeba_val50.csv, csv/clean_celeba_test200.csv (clean_celeba.csv 와 같은 형식)
  4) 점검: 신원 레이블 고유(500슬롯), 얼굴 임베딩 cos≥0.35(같은 인물) 검사 — val↔test, test 내부 / 회색 결함 비율
사용: env CUDA_VISIBLE_DEVICES= /data2/cache/pipeline/envs/frscore/bin/python tools/build_split_celeba.py
"""
import os, sys, csv, json, shutil
import numpy as np, cv2
from PIL import Image

E = "/data2/deepfake/exp256"
POOL = "/data2/FaceDataset/CelebA_HQ"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
OUT = f"{E}/split_celeba"
BAD, NEW_S, NEW_T = "img00000070", "img00000296", "img00029728"
CSV_V, CSV_T = f"{E}/csv/clean_celeba_val50.csv", f"{E}/csv/clean_celeba_test200.csv"
NS, NT = f"{E}/src256/celeba/{NEW_S}.png", f"{E}/tgt256/celeba/{NEW_T}.png"
for p in (OUT, CSV_V, CSV_T, NS, NT):
    if os.path.exists(p): sys.exit(f"이미 있음(덮어쓰기 거부): {p}")

# ── 신원·검출 정보 ─────────────────────────────────────────────────────────
orig_of = {}
for ln in open(f"{POOL}/CelebA-HQ-to-CelebA-mapping.txt").readlines()[1:]:
    p = ln.split()
    if len(p) >= 3: orig_of[int(p[0])] = p[2]
ident_of = {p[0]: int(p[1]) for p in (l.split() for l in open(f"{POOL}/identity_CelebA.txt")) if len(p) == 2}
ident = lambda sid: ident_of.get(orig_of.get(int(sid[3:])))
info = {}
for r in csv.DictReader(open("/data2/deepfake/face_swap_dataset/meta/manifest_celeba.csv")):
    info[r["orig_id"]] = dict(identity=int(r["identity"]), age=int(r["age"]), det_score=float(r["det_score"]), origin="정본")
for r in csv.DictReader(open(f"{E}/csv/manifest_extra_celeba.csv")):
    info[r["orig_id"]] = dict(identity=int(r["identity"]), age=int(r["age"]), det_score=float(r["det_score"]), origin="보충")

from insightface.app import FaceAnalysis
det = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"]); det.prepare(ctx_id=-1, det_size=(320, 320))
for sid in (NEW_S, NEW_T):                                   # 교체 쌍: 선정 규칙과 같은 검출(det 320)로 기록
    fs = det.get(cv2.imread(f"{POOL}/1024/{sid}.jpeg"))
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    info[sid] = dict(identity=ident(sid), age=int(b.age), det_score=round(float(b.det_score), 3), origin="교체(img00000070 쌍 대체)")
    assert len(fs) >= 1 and b.age >= 18

# ── 분할 ───────────────────────────────────────────────────────────────────
tid = lambda path: os.path.basename(path)[:-4]
val = [(r["pair_id"], tid(r["target"])) for r in csv.DictReader(open(f"{E}/val/pairs50.csv"))]
ev = [(r["pair_id"], tid(r["target"])) for r in csv.DictReader(open(f"{E}/csv/clean_celeba_eval200.csv"))]
k = [s for s, _ in ev].index(BAD)
test = ev[:k] + [(NEW_S, NEW_T)] + ev[k+1:]
assert len(val) == 50 and len(test) == 200 and BAD not in {s for s, _ in test}
assert set(s for s, _ in val) == {l.strip() for l in open(f"{E}/val/ids50.txt") if l.strip()}

# 1) 교체 쌍 256 저장
Image.open(f"{POOL}/1024/{NEW_S}.jpeg").convert("RGB").resize((256, 256), Image.BILINEAR).save(NS)
Image.open(f"{POOL}/1024/{NEW_T}.jpeg").convert("RGB").resize((256, 256), Image.BILINEAR).save(NT)

# 2)·3) 사본·목록
S256 = lambda s: f"{E}/src256/celeba/{s}.png"; T256 = lambda t: f"{E}/tgt256/celeba/{t}.png"
for name, pairs, csvp in (("val", val, CSV_V), ("test", test, CSV_T)):
    d = f"{OUT}/{name}"
    os.makedirs(f"{d}/source"); os.makedirs(f"{d}/target")
    with open(f"{d}/pairs.csv", "w", newline="") as f, open(csvp, "w", newline="") as g:
        w, w2 = csv.writer(f), csv.writer(g)
        w.writerow(["k", "pair_id", "source", "target"]); w2.writerow(["pair_id", "source", "target"])
        for kk, (s, t) in enumerate(pairs):
            shutil.copy2(S256(s), f"{d}/source/{s}.png"); shutil.copy2(T256(t), f"{d}/target/{t}.png")
            w.writerow([kk, s, f"{d}/source/{s}.png", f"{d}/target/{t}.png"]); w2.writerow([s, S256(s), T256(t)])
    with open(f"{d}/manifest.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["k", "role", "id", "orig_path", "identity", "age", "det_score", "origin"])
        for kk, (s, t) in enumerate(pairs):
            for role, x in (("source", s), ("target", t)):
                i = info[x]; w.writerow([kk, role, x, f"{POOL}/1024/{x}.jpeg", i["identity"], i["age"], i["det_score"], i["origin"]])
    open(f"{d}/ids.txt", "w").write("\n".join(s for s, _ in pairs) + "\n")

# 4) 점검
slots = [("val", r, x) for r, pr in (("source", 0), ("target", 1)) for x in [p[pr] for p in val]] + \
        [("test", r, x) for r, pr in (("source", 0), ("target", 1)) for x in [p[pr] for p in test]]
ids_l = [info[x]["identity"] for _, _, x in slots]
rep = {"slots": len(slots), "identity_unique": len(set(ids_l)) == len(ids_l)}
rec = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
rec.prepare(ctx_id=-1, det_size=(320, 320)); rec.det_model.det_thresh = 0.05
def emb(p):
    fs = rec.get(cv2.imread(p))
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])); return b.embedding / np.linalg.norm(b.embedding)
EM = {(sp, r, x): emb(S256(x) if r == "source" else T256(x)) for sp, r, x in slots}
keys = list(EM); M = np.stack([EM[q] for q in keys]); C = M @ M.T; np.fill_diagonal(C, -1)
hits = []
for a in range(len(keys)):
    for b in range(a + 1, len(keys)):
        if C[a, b] >= 0.35 and not (keys[a][0] == "val" and keys[b][0] == "val"):
            hits.append((keys[a], keys[b], round(float(C[a, b]), 3)))
vt = [(a, b) for a in range(len(keys)) for b in range(len(keys)) if keys[a][0] == "val" and keys[b][0] == "test"]
rep["max_cos_val_test"] = round(float(max(C[a, b] for a, b in vt)), 3)
tt = [(a, b) for a in range(len(keys)) for b in range(a + 1, len(keys)) if keys[a][0] == "test" and keys[b][0] == "test"]
rep["max_cos_test_test"] = round(float(max(C[a, b] for a, b in tt)), 3)
rep["same_person_hits(cos>=0.35, val 내부 제외)"] = hits
gray = lambda p: float((np.abs(np.asarray(Image.open(p).convert("RGB"), np.int16) - 128).max(axis=2) <= 3).mean())
g = sorted(((gray(S256(x) if r == "source" else T256(x)), x) for sp, r, x in slots if sp == "test"), reverse=True)[:3]
rep["test_gray_top3"] = [(x, round(v, 3)) for v, x in g]
json.dump(rep, open(f"{OUT}/checks.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1))
