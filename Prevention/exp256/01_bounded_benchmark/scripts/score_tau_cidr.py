# -*- coding: utf-8 -*-
"""tau/스텝 후보의 방어 성능.  사용: score_tau_cidr.py <model> [TAG ...]
score_all.py 의 표 C 와 같은 정의를 파일럿 20장에 적용한다.
  ISM  = cos(ArcFace(소스 원본), ArcFace(보호본 스왑))
  CIDR = max(0, 1 - (1-ISM_clean)/(1-ISM_prot))
"""
import os, sys, glob, json
import numpy as np
import cv2
from insightface.app import FaceAnalysis

E = "/data2/deepfake/exp256"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
M = sys.argv[1] if len(sys.argv) > 1 else "klein9b"
TAGS = sys.argv[2:] or ["T0", "I1", "I2", "V2", "V3", "G1", "G3", "G4"]
NAME = {"T0": "T0 현행(200)", "I1": "I1 tau_id-0.30", "I2": "I2 tau_id-0.21",
        "V2": "V2 tau_v0.66", "V3": "V3 tau_v0.71(200)", "G1": "G1 400스텝",
        "G3": "G3 800스텝", "G4": "G4 1600스텝", "G5": "G5 3200스텝",
        "FS8": "FaceShield e8", "FS12": "FaceShield e12", "INIT": "Initiative",
        "ANTI": "Anti-Forgery", "DFRAP": "DF-RAP"}

app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320))
app.det_model.det_thresh = 0.05

def emb(p):
    if not os.path.exists(p):
        return None
    im = cv2.imread(p)
    fs = app.get(im) if im is not None else None
    if not fs:
        return None
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    v = b.embedding
    return v / np.linalg.norm(v)

ids = [l.strip() for l in open(f"{E}/pilot/ids_pilot.txt") if l.strip()]
src = {i: emb(f"{E}/pilot/src256/{i}.png") for i in ids}

cl = [float(emb(f"{E}/tau_swaps/{M}/clean/{i}.png") @ src[i]) for i in ids
      if src.get(i) is not None and emb(f"{E}/tau_swaps/{M}/clean/{i}.png") is not None]
ism_clean = float(np.mean(cl))
print(f"[{M}] clean ISM {ism_clean:.4f}  (n={len(cl)}, 중앙 {np.median(cl):.4f})")
print(f"\n{'TAG':16s} {'n':>3s} {'ISM↓':>7s} {'±SE':>6s} {'CIDR↑':>7s} {'보호율':>7s}")
rows = []
for t in TAGS:
    v, n_ok = [], 0
    for i in ids:
        e = emb(f"{E}/tau_swaps/{M}/{t}/{i}.png")
        if e is None or src.get(i) is None:
            continue
        v.append(float(e @ src[i])); n_ok += 1
    if not v:
        print(f"{NAME.get(t,t):16s}  자산 없음"); continue
    v = np.array(v); ip = float(v.mean())
    cidr = max(0.0, 1 - (1 - ism_clean) / (1 - ip))
    prot = float((v < 0.30).mean())
    se = v.std(ddof=1) / np.sqrt(len(v))
    rows.append(dict(tag=t, n=n_ok, ism=ip, se=se, cidr=cidr, prot=prot))
    print(f"{NAME.get(t,t):16s} {n_ok:3d} {ip:7.4f} {se:6.4f} {cidr:7.4f} {prot*100:6.0f}%")
json.dump(dict(model=M, ism_clean=ism_clean, rows=rows),
          open(f"{E}/results/tau_cidr_{M}.json", "w"), indent=1, ensure_ascii=False)
print(f"\n-> results/tau_cidr_{M}.json")
