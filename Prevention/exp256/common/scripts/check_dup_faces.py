# -*- coding: utf-8 -*-
"""신원 레이블이 달라도 실제로는 같은 인물(또는 같은 사진)인 슬롯 쌍을 얼굴 임베딩으로 찾는다.
대상: 본 데이터셋 400슬롯 + 보충 100슬롯 + 파일럿 40슬롯.  ArcFace(antelopev2) 코사인.
같은 인물 평균 0.665 / 다른 인물 평균 0.005 / FAR 0.1% 임계값 0.242 (fr_threshold.json).
"""
import csv, json, itertools, warnings
import numpy as np, cv2
warnings.filterwarnings("ignore")
from insightface.app import FaceAnalysis
E = "/data2/deepfake/exp256"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05
slots = []   # (그룹, 역할, 이미지, 신원, 경로)
for r in csv.DictReader(open("/data2/deepfake/face_swap_dataset/meta/manifest_celeba.csv")):
    d = "src256" if r["role"] == "source" else "tgt256"
    slots.append(("기존400", r["role"], r["orig_id"], int(r["identity"]), f"{E}/{d}/celeba/{r['orig_id']}.png"))
for r in csv.DictReader(open(f"{E}/csv/manifest_extra50_celeba.csv")):
    slots.append(("보충100", r["role"], r["orig_id"], int(r["identity"]), r["saved"]))
for r in csv.DictReader(open(f"{E}/pilot/manifest_pilot.csv")):
    d = "src256" if r["role"] == "source" else "tgt256"
    slots.append(("파일럿40", r["role"], r["orig_id"], int(r["identity"]), f"{E}/pilot/{d}/{r['orig_id']}.png"))
emb = []
for g, role, sid, idt, p in slots:
    im = cv2.imread(p); fs = app.get(im) if im is not None else []
    if not fs: emb.append(None); continue
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])); emb.append(b.embedding / np.linalg.norm(b.embedding))
print(f"슬롯 {len(slots)}, 임베딩 실패 {sum(e is None for e in emb)}")
hits = []
for i, j in itertools.combinations(range(len(slots)), 2):
    if emb[i] is None or emb[j] is None or slots[i][2] == slots[j][2]: continue
    cs = float(emb[i] @ emb[j])
    if cs >= 0.35: hits.append((cs, slots[i], slots[j]))
hits.sort(key=lambda h: -h[0])
print(f"코사인 ≥ 0.35 쌍: {len(hits)}")
for cs, a, b in hits:
    pa = cv2.imread(a[4]).astype(float); pb = cv2.imread(b[4]).astype(float)
    pix = np.abs(pa - pb).mean() if pa.shape == pb.shape else -1
    print(f"  {cs:.3f}  {a[0]}/{a[1]} {a[2]}(신원{a[3]})  ↔  {b[0]}/{b[1]} {b[2]}(신원{b[3]})  픽셀차 {pix:.1f}")
json.dump([[cs, list(a[:4]), list(b[:4])] for cs, a, b in hits], open(f"{E}/results/dup_faces_check.json", "w"), ensure_ascii=False, indent=1)
