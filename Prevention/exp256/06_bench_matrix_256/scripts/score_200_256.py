# -*- coding: utf-8 -*-
"""256 · 정본 200장 · DiT 4종 — 베이스라인 5종 + Ours 3계보 ISM/CIDR 채점."""
import os, sys, csv, glob, math, json, time
import numpy as np, cv2
from insightface.app import FaceAnalysis
E="/data2/deepfake/exp256"
IR="/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
OUT=sys.argv[1] if len(sys.argv)>1 else f"{E}/results/score200_256.md"
LIMIT=int(sys.argv[2]) if len(sys.argv)>2 else 0      # >0 이면 표본 제한(속도 측정용)

app=FaceAnalysis(name="antelopev2",root=IR,providers=["CPUExecutionProvider"],
                 allowed_modules=["detection","recognition"])
app.prepare(ctx_id=-1,det_size=(320,320)); app.det_model.det_thresh=0.05
_c={}
def emb(p):
    if p in _c: return _c[p]
    v=None; im=cv2.imread(p) if os.path.exists(p) else None
    if im is not None:
        f=app.get(im)
        if f:
            b=max(f,key=lambda x:(x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            v=b.embedding/np.linalg.norm(b.embedding)
    _c[p]=v; return v

ids=[r[0] for r in list(csv.reader(open(f"{E}/csv/clean_celeba.csv")))[1:]]
if LIMIT: ids=ids[:LIMIT]
MODELS=["qwen2509","qwen2511","klein4b","klein9b"]
METH=[("DF-RAP","dfrap"),("FaceShield ε=8","fs8"),("FaceShield ε=12","fs12"),
      ("Initiative","init"),("Anti-Forgery","anti"),
      ("Ours CW-8 (200st)","o200e8"),("Ours CW-8 (800st)","o800e8"),("Ours CW-12 (800st)","o800e12")]
t0=time.time()
# 보호본 품질
qual={}
for lab,g in METH:
    v=[]
    for i in ids:
        a=f"{E}/src256/celeba/{i}.png"; b=f"{E}/prot/celeba/{g}/{i}.png"
        if not os.path.exists(b): continue
        A=cv2.imread(a).astype(float); B=cv2.imread(b).astype(float)
        d=B-A; mse=(d**2).mean()
        v.append((10*math.log10(255**2/max(mse,1e-12)), float(np.abs(d).max()), math.sqrt(mse)/255))
    qual[lab]=np.mean(v,0) if v else None
print(f"[{time.time()-t0:6.1f}s] 보호본 품질 완료", flush=True)

L=[]
def s(x=""): L.append(x); print(x, flush=True)
s(f"256 · 정본 200장 · DiT 4종 — 베이스라인 vs Ours")
s("="*94)
s(f"세트: csv/clean_celeba.csv (CelebA-HQ 앞200 ↔ 뒤200 역순 1:1), n={len(ids)}")
s("CIDR = max(0, 1 − (1−ISM_clean)/(1−ISM_prot)).  ISM = cos(원본 소스, 보호본 합성).")
s()
s("## 보호본 자체 품질 (원본 소스 ↔ 보호본)")
s(f"  {'기법':20s} {'PSNR↑':>7s} {'L∞↓':>5s} {'L2↓':>7s}")
for lab,_ in METH:
    q=qual[lab]
    if q is not None: s(f"  {lab:20s} {q[0]:7.2f} {q[1]:5.0f} {q[2]:7.4f}")
s()
res={}
for mi,m in enumerate(MODELS):
    cl={}
    for i in ids:
        a=emb(f"{E}/src256/celeba/{i}.png"); b=emb(f"{E}/swaps/celeba/clean/{m}/{i}.png")
        if a is not None and b is not None: cl[i]=float(a@b)
    use=[i for i in cl if cl[i]>=0.238]
    base=float(np.mean([cl[i] for i in use])) if use else float("nan")
    s(f"## {m}   유효 {len(use)}/{len(ids)}장   분모 clean ISM {base:.4f}")
    s(f"  {'기법':20s} {'n':>3s} {'ISM↓':>7s} {'CIDR↑':>7s} {'L∞↓':>5s}")
    res[m]={}
    for lab,g in METH:
        v=[]
        for i in use:
            e=emb(f"{E}/swaps/celeba/{g}/{m}/{i}.png")
            if e is not None: v.append(float(e@emb(f"{E}/src256/celeba/{i}.png")))
        if not v: s(f"  {lab:20s}  자산 없음"); continue
        ip=float(np.mean(v)); cd=max(0.,1-(1-base)/(1-ip)) if ip<1 else 0.
        res[m][lab]={"n":len(v),"ism":ip,"cidr":cd}
        s(f"  {lab:20s} {len(v):3d} {ip:7.4f} {cd:7.3f} {qual[lab][1]:5.0f}")
    s()
    print(f"[{time.time()-t0:6.1f}s] {m} 완료 ({mi+1}/4)", flush=True)
s("## 모델 평균 CIDR")
s(f"  {'기법':20s} " + "".join(f"{m[:8]:>10s}" for m in MODELS) + f"{'평균':>9s}")
for lab,_ in METH:
    v=[res[m][lab]["cidr"] for m in MODELS if lab in res[m]]
    if v: s(f"  {lab:20s} " + "".join(f"{res[m][lab]['cidr']:10.3f}" for m in MODELS if lab in res[m]) + f"{np.mean(v):9.3f}")
s()
s(f"총 소요 {time.time()-t0:.0f}초")
open(OUT,"w").write("```\n"+"\n".join(L)+"\n```\n")
json.dump(res, open(OUT.replace(".md",".json"),"w"), ensure_ascii=False, indent=1)
print(f"-> {OUT}", flush=True)
