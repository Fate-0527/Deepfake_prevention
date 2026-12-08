# -*- coding: utf-8 -*-
"""현재 완성된 자산만으로 CIDR 표를 낸다. 모델별로 가용 조건이 달라 따로 출력."""
import os, sys, json
import numpy as np, cv2
from insightface.app import FaceAnalysis
E="/data2/deepfake/exp256"
IR="/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
NAME={"o800e8":"Ours 800 e8 (최종)","o200e8":"Ours 200 e8","fs8":"FaceShield e8",
      "fs12":"FaceShield e12","init":"Initiative","anti":"Anti-Forgery","dfrap":"DF-RAP"}
app=FaceAnalysis(name="antelopev2",root=IR,providers=["CPUExecutionProvider"],
                 allowed_modules=["detection","recognition"])
app.prepare(ctx_id=-1,det_size=(320,320)); app.det_model.det_thresh=0.05
C={}
def emb(p):
    if p in C: return C[p]
    e=None
    if os.path.exists(p):
        im=cv2.imread(p); fs=app.get(im) if im is not None else None
        if fs:
            b=max(fs,key=lambda x:(x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            v=b.embedding; e=v/np.linalg.norm(v)
    C[p]=e; return e
ids=[l.strip() for l in open(f"{E}/ids_celeba.txt") if l.strip()]
src={i:emb(f"{E}/src256/celeba/{i}.png") for i in ids}
out={}
for M in ["qwen2509","qwen2511","klein9b","klein4b"]:
    cl=[float(emb(f"{E}/swaps/celeba/clean/{M}/{i}.png")@src[i]) for i in ids
        if src.get(i) is not None and emb(f"{E}/swaps/celeba/clean/{M}/{i}.png") is not None]
    if len(cl)<100: continue
    ic=float(np.mean(cl))
    rows=[]
    for c in ["o800e8","o200e8","fs12","fs8","init","dfrap","anti"]:
        d=f"{E}/swaps/celeba/{c}/{M}"
        if not os.path.isdir(d) or len(os.listdir(d))<200: continue
        v=[float(emb(f"{d}/{i}.png")@src[i]) for i in ids
           if src.get(i) is not None and emb(f"{d}/{i}.png") is not None]
        if len(v)<100: continue
        v=np.array(v); ip=float(v.mean())
        rows.append((c, ip, max(0.0,1-(1-ic)/(1-ip)), float((v<0.30).mean()), v.std(ddof=1)/np.sqrt(len(v))))
    out[M]=(ic,rows)
    print(f"\n=== {M}  (clean ISM {ic:.4f}, n={len(cl)}) ===")
    print(f"{'조건':20s}{'ISM↓':>8s}{'±SE':>7s}{'CIDR↑':>8s}{'보호율':>8s}")
    for c,ip,cd,pr,se in rows:
        print(f"{NAME[c]:20s}{ip:8.4f}{se:7.4f}{cd:8.4f}{pr*100:7.0f}%")
json.dump({m:{"clean":v[0],"rows":[list(r) for r in v[1]]} for m,v in out.items()},
          open(f"{E}/results/cidr_now.json","w"), indent=1, ensure_ascii=False)
print(f"\n-> results/cidr_now.json")
