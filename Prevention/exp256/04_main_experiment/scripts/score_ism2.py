# -*- coding: utf-8 -*-
"""논문 표 3 형식: 소스 원본 ↔ 보호본 합성의 신원 유사도 ISM 과 은닉률 CIDR.
사용: score_ism2.py <ids_file> <모델[,모델...]> [--tag 이름]
인코더는 논문과 같이 ArcFace, VGG-Face 두 가지만 쓴다.
  ISM  = cos(FR(소스 원본), FR(보호본 합성))
  CIDR = max(0, 1 - (1-ISM_clean)/(1-ISM_prot))      분모는 같은 모델의 clean 스왑
"""
import os, sys, csv
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, cv2

E = "/data2/deepfake/exp256"; P = "/data2/deepfake/DeepFake_Prevention/Prevention"
IDS, MODELS = sys.argv[1], sys.argv[2].split(",")
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "ism2"
ids = [l.strip() for l in open(IDS) if l.strip()]
C20 = f"{E}/runs/confirm20/swaps"
CONDS = [("Clean",            E + "/swaps/celeba/clean/{m}/{i}.png"),
         ("DF-RAP",           E + "/swaps/celeba/dfrap/{m}/{i}.png"),
         ("FaceShield e8",    E + "/swaps/celeba/fs8/{m}/{i}.png"),
         ("FaceShield e12",   E + "/swaps/celeba/fs12/{m}/{i}.png"),
         ("Initiative",       E + "/swaps/celeba/init/{m}/{i}.png"),
         ("Anti-Forgery",     E + "/swaps/celeba/anti/{m}/{i}.png"),
         ("Ours t0.85/0.75",  C20 + "/{m}/C_V085_I075/{i}.png"),
         ("Ours t0.75/0.70",  C20 + "/{m}/C_V075_I070/{i}.png"),
         ("Ours t0.70/0.65",  C20 + "/{m}/C_V070_I065/{i}.png"),
         ("Ours t0.65/0.65",  C20 + "/{m}/C_V065_I065/{i}.png")]
SRC = E + "/src256/celeba/{i}.png"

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

ISM = {}
for name, pat in CONDS:
    for m in MODELS:
        A, V = [], []
        for i in ids:
            sa, sv = embs(SRC.format(i=i))
            pa, pv = embs(pat.format(m=m, i=i))
            if sa is not None and pa is not None: A.append(float(sa @ pa))
            if sv is not None and pv is not None: V.append(float(sv @ pv))
        ISM[(name, m)] = (np.mean(A) if A else None, np.mean(V) if V else None, len(A))

cidr = lambda c, p: max(0.0, 1 - (1 - c) / (1 - p)) if (c is not None and p is not None and p < 1) else None
rows, out = [], []
def W(s=""): out.append(s); print(s, flush=True)
W(f"# [표] 소스 원본 ↔ 보호본 합성 — ISM 과 CIDR (이미지 {len(ids)}장)")
W()
W("```")
W(f"{'Method':18s}" + "".join(f"{m:^22s}" for m in MODELS) + f"{'Average':^22s}")
W(" " * 18 + "".join(f"{'ArcF ISM↓':>11s}{'CIDR↑':>11s}" for _ in MODELS) * 1 + f"{'ArcF ISM↓':>11s}{'CIDR↑':>11s}")
for name, _ in CONDS:
    l = f"{name:18s}"; xs, cs = [], []
    for m in MODELS:
        a = ISM[(name, m)][0]; c0 = ISM[("Clean", m)][0]
        cd = 0.0 if name == "Clean" else cidr(c0, a)
        l += f"{a:11.3f}{cd:11.3f}" if a is not None else f"{'–':>11s}{'–':>11s}"
        if a is not None: xs.append(a); cs.append(cd)
    l += f"{np.mean(xs):11.3f}{np.mean(cs):11.3f}" if xs else ""
    W(l)
W("```")
W()
W("```")
W(f"{'Method':18s}" + "".join(f"{m:^22s}" for m in MODELS) + f"{'Average':^22s}")
W(" " * 18 + "".join(f"{'VGGF ISM↓':>11s}{'CIDR↑':>11s}" for _ in MODELS) + f"{'VGGF ISM↓':>11s}{'CIDR↑':>11s}")
for name, _ in CONDS:
    l = f"{name:18s}"; xs, cs = [], []
    for m in MODELS:
        v = ISM[(name, m)][1]; c0 = ISM[("Clean", m)][1]
        cd = 0.0 if name == "Clean" else cidr(c0, v)
        l += f"{v:11.3f}{cd:11.3f}" if v is not None else f"{'–':>11s}{'–':>11s}"
        if v is not None: xs.append(v); cs.append(cd)
    l += f"{np.mean(xs):11.3f}{np.mean(cs):11.3f}" if xs else ""
    W(l)
W("```")
for name, _ in CONDS:
    for m in MODELS:
        a, v, n = ISM[(name, m)]
        rows.append([name, m, n, f"{a:.4f}" if a is not None else "",
                     f"{cidr(ISM[('Clean',m)][0], a):.4f}" if a is not None and name != "Clean" else "",
                     f"{v:.4f}" if v is not None else "",
                     f"{cidr(ISM[('Clean',m)][1], v):.4f}" if v is not None and name != "Clean" else ""])
with open(f"{E}/results/{TAG}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cond","model","n","arc_ism","arc_cidr","vgg_ism","vgg_cidr"]); w.writerows(rows)
open(f"{E}/results/{TAG}.md", "w").write("\n".join(out) + "\n")
print(f"\n-> {E}/results/{TAG}.csv , {TAG}.md")
