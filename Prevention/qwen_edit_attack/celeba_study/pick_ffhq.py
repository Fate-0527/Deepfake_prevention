# -*- coding: utf-8 -*-
"""Pick N pose-diverse ADULT faces from the FFHQ shard.
FFHQ has no pose annotation, so derive yaw from the 5 landmarks (eye-nose asymmetry)
and use insightface's age estimate to drop infants/children.
Run (insightface env): CUDA_VISIBLE_DEVICES=1 python celeba_study/pick_ffhq.py
"""
import os, glob, json, numpy as np, cv2
from PIL import Image
from insightface.app import FaceAnalysis

SRC="/data2/FaceDataset/FFHQ/images"
OUT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study"
IR="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
N_SCAN=int(os.environ.get("N_SCAN","260"))   # how many to scan
N_PICK=int(os.environ.get("N_PICK","10"))
MIN_AGE=int(os.environ.get("MIN_AGE","18"))

app=FaceAnalysis(name="antelopev2", root=IR, providers=["CUDAExecutionProvider","CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640,640)); app.det_model.det_thresh=0.1

def yaw_proxy(kps):
    """+ = turned to image right. nose offset relative to eye midpoint, normalised by eye distance."""
    le,re,nose = kps[0],kps[1],kps[2]
    eyec=(le+re)/2.0; ipd=np.linalg.norm(re-le)+1e-6
    return float((nose[0]-eyec[0])/ipd)

rows=[]
for f in sorted(glob.glob(os.path.join(SRC,"*.webp")))[:N_SCAN]:
    im=cv2.imread(f)
    if im is None:
        im=cv2.cvtColor(np.asarray(Image.open(f).convert("RGB")),cv2.COLOR_RGB2BGR)
    fc=app.get(im)
    if len(fc)!=1: continue                       # exactly one clean face
    g=fc[0]
    if getattr(g,"age",0) < MIN_AGE: continue     # drop infants/children
    bb=g['bbox']; area=(bb[2]-bb[0])*(bb[3]-bb[1])/(im.shape[0]*im.shape[1])
    rows.append(dict(path=f, yaw=yaw_proxy(g['kps']), age=int(g.age),
                     sex=str(g.sex), face_frac=float(area)))
print(f"scanned {N_SCAN}, usable adults: {len(rows)}")

# drop yaw outliers (landmark artifacts), then spread over yaw with a 50/50 sex split
rows=[r for r in rows if abs(r["yaw"])<1.5]
print(f"after yaw-outlier filter: {len(rows)}")
picked=[]
for sex in ("M","F"):
    sub=sorted([r for r in rows if r["sex"]==sex], key=lambda r:r["yaw"])
    if not sub: continue
    ys=np.array([r["yaw"] for r in sub])
    targets=np.linspace(ys.min(), ys.max(), N_PICK//2)
    used=set()
    for t in targets:
        for o in np.argsort(np.abs(ys-t)):
            if int(o) not in used:
                used.add(int(o)); picked.append(sub[int(o)]); break
picked.sort(key=lambda r:r["yaw"])

print(f"\n{'file':>14}{'yaw':>8}{'age':>5}{'sex':>4}{'face%':>8}")
print("-"*42)
for r in picked:
    print(f"{os.path.basename(r['path']):>14}{r['yaw']:+8.3f}{r['age']:5d}{r['sex']:>4}{r['face_frac']*100:7.1f}%")
json.dump(picked, open(os.path.join(OUT,"ffhq_picks.json"),"w"), indent=1)
print(f"\nsaved {OUT}/ffhq_picks.json  ({len(picked)} sources)")
