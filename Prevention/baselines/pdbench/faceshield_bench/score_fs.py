# -*- coding: utf-8 -*-
"""Score FaceShield-protocol baselines: ISM (source vs swap) + CIDR + imperceptibility (PSNR/SSIM).
ISM = cos(ArcFace(swap_i), ArcFace(source_i))  -- lower = better protection.
CIDR = 1 - (1-ISM_clean)/(1-ISM_prot)          -- higher = better.
CPU only (antelopev2). Run: CUDA_VISIBLE_DEVICES="" /data2/cache/pipeline/envs/instantid_faceswap/bin/python score_fs.py
"""
import os, glob, json, csv, cv2, numpy as np
from insightface.app import FaceAnalysis
from skimage.metrics import structural_similarity as ssim
HERE=os.path.dirname(os.path.abspath(__file__))
IR='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap'
L=json.load(open(f'{HERE}/bench_lists.json'))
METHODS=['faceshield','pgd','leat','disrupting','anti','cmua','df_rap']
app=FaceAnalysis(name='antelopev2', root=IR, providers=['CPUExecutionProvider'])
app.prepare(ctx_id=-1, det_size=(640,640)); app.det_model.det_thresh=0.05
_c={}
def emb(p):
    if p in _c: return _c[p]
    im=cv2.imread(p); r=None
    if im is not None:
        f=app.get(im)
        if f: r=sorted(f,key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']
    _c[p]=r; return r
def cos(a,b): return None if (a is None or b is None) else float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
def imperc(a,b):
    A=cv2.imread(a).astype(np.float32)/255.; B=cv2.imread(b).astype(np.float32)/255.
    if A.shape!=B.shape: A=cv2.resize(A,(B.shape[1],B.shape[0]),interpolation=cv2.INTER_AREA)
    mse=float(((A-B)**2).mean()); psnr=99.0 if mse==0 else 10*np.log10(1.0/mse)
    return psnr, float(ssim(A,B,channel_axis=2,data_range=1.0))

summary=[]
for DS in ('celebahq','vggface2hq'):
    OUT=f'{HERE}/out/{DS}'; SRC=L[DS]['source']
    if not os.path.isdir(OUT): continue
    N=len(SRC)
    per={'clean':[]}; imp={m:[] for m in METHODS}
    for m in METHODS: per[m]=[]
    for i in range(N):
        sid=f'{i:03d}'; se=emb(SRC[i])
        cp=f'{OUT}/clean/swap/{sid}.png'
        if os.path.exists(cp):
            v=cos(emb(cp),se);  per['clean'].append(v) if v is not None else None
        for m in METHODS:
            sp=f'{OUT}/{m}/swap/{sid}.png'; pp=f'{OUT}/{m}/protected/{sid}.png'
            if os.path.exists(sp):
                v=cos(emb(sp),se); per[m].append(v) if v is not None else None
            if os.path.exists(pp):
                imp[m].append(imperc(SRC[i],pp))
    def mean(x): x=[v for v in x if v is not None]; return (sum(x)/len(x)) if x else float('nan')
    ismc=mean(per['clean'])
    print(f'\n===== {DS}  (N={N}, clean ISM={ismc:.4f}, faces_detected_clean={len([v for v in per["clean"] if v is not None])}) =====')
    print(f'{"method":12s}{"ISM_prot":>10s}{"CIDR":>8s}{"protect%":>9s}{"PSNR":>8s}{"SSIM":>7s}{"n":>5s}')
    print(f'{"clean":12s}{ismc:>10.4f}{"-":>8s}{"-":>9s}{"-":>8s}{"-":>7s}{len([v for v in per["clean"] if v is not None]):>5d}')
    for m in METHODS:
        ip=mean(per[m]); cidr=max(0.0,1-(1-ismc)/(1-ip)) if ip<1 else 0.0
        prot=100.0*(1 - ip/ismc) if ismc>0 else float('nan')
        ps=mean([a for a,_ in imp[m]]); ss=mean([b for _,b in imp[m]])
        n=len([v for v in per[m] if v is not None])
        print(f'{m:12s}{ip:>10.4f}{cidr:>8.3f}{prot:>8.1f}%{ps:>8.2f}{ss:>7.3f}{n:>5d}')
        summary.append([DS,m,round(ismc,4),round(ip,4),round(cidr,3),round(ps,2),round(ss,3),n])
with open(f'{HERE}/scores.csv','w',newline='') as fp:
    w=csv.writer(fp); w.writerow(['dataset','method','ISM_clean','ISM_prot','CIDR','PSNR','SSIM','n']); w.writerows(summary)
print('\nsaved scores.csv')
