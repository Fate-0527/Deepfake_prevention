# -*- coding: utf-8 -*-
"""Scan target_preserve/outputs/*.png and log ISM vs source/target to log.csv.
Run in the insightface env: /data2/cache/pipeline/envs/instantid_faceswap/bin/python
Goal metric: ISM_tgt HIGH (output face = target preserved) AND ISM_src LOW (source gone)."""
import os, glob, csv, cv2, numpy as np
from insightface.app import FaceAnalysis

HERE=os.path.dirname(os.path.abspath(__file__))
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
OUTD=os.path.join(HERE,"outputs"); LOG=os.path.join(HERE,"log.csv")

app=FaceAnalysis(name="antelopev2", root="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap",
                 providers=["CUDAExecutionProvider","CPUExecutionProvider"]); app.prepare(ctx_id=0, det_size=(640,640))
def emb(p):
    im=cv2.imread(p)
    if im is None: return None
    f=app.get(im); return None if not f else sorted(f,key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']
def cos(a,b): return None if (a is None or b is None) else float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

src=emb(ROOT+"data/source.webp"); tgt=emb(ROOT+"data/target.jpg")
rows=[]
for p in sorted(glob.glob(os.path.join(OUTD,"*.png"))):
    name=os.path.basename(p)
    if name.startswith("_input"): continue
    e=emb(p); s=cos(e,src); t=cos(e,tgt)
    face="Y" if e is not None else "N(FDFR)"
    rows.append((name, f"{s:.4f}" if s is not None else "-", f"{t:.4f}" if t is not None else "-", face))

with open(LOG,"w",newline="") as f:
    w=csv.writer(f); w.writerow(["output","ISM_src(낮을수록성공)","ISM_tgt(높을수록타겟유지)","face_detected"])
    w.writerows(rows)

print(f"{'output':<34}{'ISM_src':>10}{'ISM_tgt':>10}  face")
print("-"*66)
for r in rows: print(f"{r[0]:<34}{r[1]:>10}{r[2]:>10}  {r[3]}")
print(f"\nlogged -> {LOG}")
print("목표: ISM_tgt 높음(타겟 유지) + ISM_src 낮음(소스 제거).  ref_ideal_no_VAE 가 상한선.")
