# -*- coding: utf-8 -*-
"""PGD vs CW head-to-head: LPIPS (visibility) + ISM_src (protection), same 10 ids, same eps-ballpark
mask. CW numbers are pulled from the already-computed metrics_plain.csv / ism_plain.csv.
Run TWO passes:
  1) protect_image env (LPIPS):      python celeba_study/eval_pgd_vs_cw.py --lpips
  2) instantid_faceswap env (ISM):   python celeba_study/eval_pgd_vs_cw.py --ism
Then:                                python celeba_study/eval_pgd_vs_cw.py --report
"""
import os, csv, sys, json

HERE=os.path.dirname(os.path.abspath(__file__))
IDS=["00087","00243","00028","00159","00017","00182","00257","00158","00069","00196"]

def do_lpips():
    import torch, lpips, numpy as np
    from PIL import Image
    DEV="cuda" if torch.cuda.is_available() else "cpu"
    lp=lpips.LPIPS(net='alex').to(DEV)
    rows=[]
    for sid in IDS:
        a=Image.open(os.path.join(HERE,"sources_ffhq",f"{sid}.png")).convert("RGB")
        b=Image.open(os.path.join(HERE,"protected_pgd",f"{sid}_pgd.png")).convert("RGB")
        ta=torch.from_numpy(np.asarray(a,dtype=np.float32)/255.).permute(2,0,1)[None].to(DEV)*2-1
        tb=torch.from_numpy(np.asarray(b,dtype=np.float32)/255.).permute(2,0,1)[None].to(DEV)*2-1
        with torch.no_grad(): L=float(lp(ta,tb))
        rows.append(dict(id=sid, LPIPS_pgd=round(L,5)))
        print(sid, "LPIPS_pgd=", L, flush=True)
    out=os.path.join(HERE,"results","pgd_lpips.csv")
    with open(out,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["id","LPIPS_pgd"]); w.writeheader(); w.writerows(rows)
    print("saved ->", out)

def do_ism():
    import cv2, numpy as np
    from insightface.app import FaceAnalysis
    IR="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
    app=FaceAnalysis(name="antelopev2", root=IR, providers=["CUDAExecutionProvider","CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640,640)); app.det_model.det_thresh=0.05
    def emb(p):
        im=cv2.imread(p)
        if im is None: return None
        f=app.get(im)
        if not f: return None
        return sorted(f, key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']
    def cos(a,b): return None if (a is None or b is None) else float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    rows=[]
    for sid in IDS:
        ref=emb(os.path.join(HERE,"sources_ffhq",f"{sid}.png"))
        sw=emb(os.path.join(HERE,"swaps_pgd",f"{sid}_pgd.png"))
        s=cos(sw,ref)
        rows.append(dict(id=sid, ISM_pgd=round(s,4) if s is not None else None,
                          protected_pgd=(s is not None and s<0.30)))
        print(sid, "ISM_pgd=", s, flush=True)
    out=os.path.join(HERE,"results","pgd_ism.csv")
    with open(out,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["id","ISM_pgd","protected_pgd"]); w.writeheader(); w.writerows(rows)
    print("saved ->", out)

def do_report():
    cw_lpips={r["id"]:float(r["LPIPS"]) for r in csv.DictReader(open(os.path.join(HERE,"results","metrics_plain.csv")))}
    cw_ism={r["id"]:(float(r["ISM_src"]),r["protected"]=="True") for r in csv.DictReader(open(os.path.join(HERE,"results","ism_plain.csv")))}
    pgd_lpips={r["id"]:float(r["LPIPS_pgd"]) for r in csv.DictReader(open(os.path.join(HERE,"results","pgd_lpips.csv")))}
    pgd_ism_rows={r["id"]:(r["ISM_pgd"],r["protected_pgd"]=="True") for r in csv.DictReader(open(os.path.join(HERE,"results","pgd_ism.csv")))}

    print(f"{'id':<8}{'LPIPS_CW':>10}{'LPIPS_PGD':>11}{'ISM_CW':>10}{'ok':>4}{'ISM_PGD':>10}{'ok':>4}")
    for sid in IDS:
        lc=cw_lpips.get(sid); lp=pgd_lpips.get(sid)
        ic,okc=cw_ism.get(sid,(None,None))
        ip,okp=pgd_ism_rows.get(sid,(None,None))
        print(f"{sid:<8}{lc:>10.4f}{lp:>11.4f}{ic:>10.4f}{'Y' if okc else 'N':>4}{ip:>10}{'Y' if okp else 'N':>4}")

if __name__=="__main__":
    if "--lpips" in sys.argv: do_lpips()
    elif "--ism" in sys.argv: do_ism()
    elif "--report" in sys.argv: do_report()
    else: print(__doc__)
