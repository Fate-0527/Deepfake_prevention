# -*- coding: utf-8 -*-
"""Compute ISM_src (protection metric) for every swapped image in the FFHQ study:
cosine(embedding(swap output), embedding(original UNPROTECTED source)).
Protected == ISM_src < 0.30 (identity hidden after swap).
Merges into results/metrics_{METHOD}.csv (adds ISM_src, protected columns) and
writes results/ism_{METHOD}.csv standalone.
Run (insightface env): /data2/cache/pipeline/envs/instantid_faceswap/bin/python celeba_study/score_ism.py
"""
import os, glob, csv, cv2, numpy as np
from insightface.app import FaceAnalysis

HERE=os.path.dirname(os.path.abspath(__file__))
IR="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
METHOD=os.environ.get("METHOD","plain")
SWAPD=os.path.join(HERE,"swaps"); SRCD=os.path.join(HERE,"sources_ffhq")

app=FaceAnalysis(name="antelopev2", root=IR, providers=["CUDAExecutionProvider","CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640,640)); app.det_model.det_thresh=0.05

def emb(p):
    im=cv2.imread(p)
    if im is None: return None
    f=app.get(im)
    if not f: return None
    return sorted(f, key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']

def cos(a,b):
    return None if (a is None or b is None) else float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

rows=[]
for p in sorted(glob.glob(os.path.join(SWAPD,f"*_{METHOD}.png"))):
    sid=os.path.basename(p).split("_")[0]
    ref=os.path.join(SRCD,f"{sid}.png")
    if not os.path.exists(ref): continue
    e_swap=emb(p); e_ref=emb(ref)
    s=cos(e_swap,e_ref)
    rows.append(dict(id=sid, ISM_src=round(s,4) if s is not None else None,
                      protected=(s is not None and s<0.30),
                      detected=(e_swap is not None and e_ref is not None)))
    print(f"{sid}  ISM_src={s}", flush=True)

out=os.path.join(HERE,"results",f"ism_{METHOD}.csv")
with open(out,"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["id","ISM_src","protected","detected"]); w.writeheader(); w.writerows(rows)

vals=[r["ISM_src"] for r in rows if r["ISM_src"] is not None]
n_prot=sum(1 for r in rows if r["protected"])
n_det=sum(1 for r in rows if r["detected"])
print(f"\n{len(rows)} rows -> {out}")
print(f"  detected face: {n_det}/{len(rows)}")
print(f"  ISM_src mean {np.mean(vals):.4f}  median {np.median(vals):.4f}  max {np.max(vals):.4f}  min {np.min(vals):.4f}")
print(f"  protected (ISM<0.30): {n_prot}/{len(rows)} ({100*n_prot/len(rows):.1f}%)")
