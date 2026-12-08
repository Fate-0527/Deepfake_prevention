# -*- coding: utf-8 -*-
"""Score the step_ablation.py swap outputs: ISM_src of each swap vs the ORIGINAL
unprotected source (data/source.webp), for both the clean and protected cases.
Decision: pick the smallest step count where clean ISM stays >=0.30 (still
recognizable) AND protected ISM stays <0.30 (still hidden) -- i.e. matches the
40-step baseline verdict (clean=0.5703, protected=0.2247).
Run (insightface env): /data2/cache/pipeline/envs/instantid_faceswap/bin/python celeba_study/score_step_ablation.py
"""
import os, glob, cv2, numpy as np
from insightface.app import FaceAnalysis

HERE=os.path.dirname(os.path.abspath(__file__))
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
IR="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
STEPD=os.path.join(HERE,"results","steps")
REF=ROOT+"data/source.webp"  # original unprotected identity reference (same for both cases)

app=FaceAnalysis(name="antelopev2", root=IR, providers=["CUDAExecutionProvider","CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640,640))

def emb(p):
    im=cv2.imread(p)
    if im is None: return None
    f=app.get(im)
    if not f: return None
    return sorted(f, key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']

def cos(a,b):
    return None if (a is None or b is None) else float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

ref_emb=emb(REF)
print(f"reference: {REF}  detected={ref_emb is not None}")

rows=[]
for p in sorted(glob.glob(os.path.join(STEPD,"*.png"))):
    name=os.path.basename(p)
    tag, sN = name[:-4].rsplit("_s",1)
    n=int(sN)
    e=emb(p)
    s=cos(e, ref_emb)
    rows.append((tag, n, s, e is not None))

rows.sort(key=lambda r:(r[0], -r[1]))
print(f"\n{'case':<10}{'steps':>6}{'ISM_src':>10}  verdict")
print("-"*44)
for tag,n,s,det in rows:
    if s is None:
        v="NO FACE"
    elif tag=="clean":
        v="OK (>=0.30)" if s>=0.30 else "FAIL (<0.30, lost identity)"
    else:
        v="OK (<0.30, protected)" if s<0.30 else "FAIL (>=0.30, protection broken)"
    print(f"{tag:<10}{n:>6}{s:>10.4f}  {v}")

print("\nBASELINE (40 steps): clean=0.5703 protected=0.2247")
clean={n:s for t,n,s,d in rows if t=="clean"}
prot ={n:s for t,n,s,d in rows if t=="protected"}
ok=[n for n in sorted(clean) if clean[n] is not None and clean[n]>=0.30
                              and prot.get(n) is not None and prot[n]<0.30]
if ok:
    print(f"\n=> smallest step count preserving BOTH verdicts: {min(ok)}")
else:
    print("\n=> NO step count in the tested set preserves both verdicts; keep 40 (or test intermediate values)")
