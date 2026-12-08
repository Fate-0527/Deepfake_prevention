# -*- coding: utf-8 -*-
"""NullSwap 표 3 형식: 원본 합성과 보호본 합성 사이의 신원 유사도.
사용: score_swapsim.py <ids_file> <모델[,모델...]> [--tag 이름]

  값 = cos( FR(원본 합성), FR(보호본 합성) )   낮을수록 합성이 많이 달라진 것
생성이 결정적(시드 고정)이므로 차이는 전부 섭동 때문이다.
NullSwap 표 3 과 같은 원값 코사인만 싣는다 (1-cos 같은 파생 지표는 만들지 않는다).
인코더: ArcFace(antelopev2/glintr100), VGG-Face(deepface)
"""
import os, sys, csv
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, cv2

E = "/data2/deepfake/exp256"; P = "/data2/deepfake/DeepFake_Prevention/Prevention"
IDS, MODELS = sys.argv[1], sys.argv[2].split(",")
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "swapsim"
ids = [l.strip() for l in open(IDS) if l.strip()]
C20 = f"{E}/runs/confirm20/swaps"
CONDS = [("DF-RAP",          E + "/swaps/celeba/dfrap/{m}/{i}.png"),
         ("FaceShield e8",   E + "/swaps/celeba/fs8/{m}/{i}.png"),
         ("FaceShield e12",  E + "/swaps/celeba/fs12/{m}/{i}.png"),
         ("Initiative",      E + "/swaps/celeba/init/{m}/{i}.png"),
         ("Anti-Forgery",    E + "/swaps/celeba/anti/{m}/{i}.png"),
         ("Ours t0.85/0.75", C20 + "/{m}/C_V085_I075/{i}.png"),
         ("Ours t0.75/0.70", C20 + "/{m}/C_V075_I070/{i}.png"),
         ("Ours t0.70/0.65", C20 + "/{m}/C_V070_I065/{i}.png"),
         ("Ours t0.65/0.65", C20 + "/{m}/C_V065_I065/{i}.png")]
CLEAN = E + "/swaps/celeba/clean/{m}/{i}.png"

from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root=f"{P}/Instant/InstantID-faceswap",
                   providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05
from deepface import DeepFace
DeepFace.build_model("VGG-Face")

_c = {}
def embs(p):
    if p in _c: return _c[p]
    im = cv2.imread(p)
    if im is None: return _c.setdefault(p, (None, None))
    fs = app.get(im)
    if not fs: return _c.setdefault(p, (None, None))
    f = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    a = f.embedding / np.linalg.norm(f.embedding)
    x1, y1, x2, y2 = f.bbox
    cx, cy, w, h = (x1+x2)/2, (y1+y2)/2, (x2-x1)*1.3, (y2-y1)*1.3
    H, W = im.shape[:2]
    crop = im[max(0,int(cy-h/2)):min(H,int(cy+h/2)), max(0,int(cx-w/2)):min(W,int(cx+w/2))]
    v = None
    if crop.size:
        try:
            v = np.array(DeepFace.represent(img_path=cv2.resize(crop, (224, 224))[:, :, ::-1],
                                            model_name="VGG-Face", detector_backend="skip",
                                            enforce_detection=False)[0]["embedding"])
            v = v / np.linalg.norm(v)
        except Exception: v = None
    return _c.setdefault(p, (a, v))

rows, out = [], []
def W(s=""): out.append(s); print(s, flush=True)
W(f"# [표] 보호본 합성의 신원 인식 — 원본 합성 ↔ 보호본 합성 코사인 (이미지 {len(ids)}장)")
W("낮을수록 합성이 많이 바뀐 것. 원값 코사인 (NullSwap 표 3 형식).")
W()
W("```")
W(f"{'Method':18s}" + "".join(f"{m:^20s}" for m in MODELS) + f"{'Average':^20s}")
W(" " * 18 + "".join(f"{'ArcF↓':>10s}{'VGGF↓':>10s}" for _ in MODELS) + f"{'ArcF↓':>10s}{'VGGF↓':>10s}")
for name, pat in CONDS:
    line = f"{name:18s}"; allA, allV = [], []
    for m in MODELS:
        A, V = [], []
        for i in ids:
            ca, cv_ = embs(CLEAN.format(m=m, i=i))
            pa, pv = embs(pat.format(m=m, i=i))
            if ca is not None and pa is not None: A.append(float(ca @ pa))
            if cv_ is not None and pv is not None: V.append(float(cv_ @ pv))
        line += f"{np.mean(A):10.3f}{np.mean(V):10.3f}" if A else f"{'–':>10s}{'–':>10s}"
        allA += A; allV += V
        rows.append([name, m, len(A), f"{np.mean(A):.4f}" if A else "", f"{np.mean(V):.4f}" if V else ""])
    line += f"{np.mean(allA):10.3f}{np.mean(allV):10.3f}" if allA else ""
    rows.append([name, "AVG", len(allA), f"{np.mean(allA):.4f}" if allA else "", f"{np.mean(allV):.4f}" if allV else ""])
    W(line)
W("```")
with open(f"{E}/results/{TAG}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cond", "model", "n", "arcface_cos", "vggface_cos"]); w.writerows(rows)
open(f"{E}/results/{TAG}.md", "w").write("\n".join(out) + "\n")
print(f"\n-> {E}/results/{TAG}.csv , {TAG}.md")
