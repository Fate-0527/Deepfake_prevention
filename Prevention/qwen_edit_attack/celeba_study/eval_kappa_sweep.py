# -*- coding: utf-8 -*-
"""Score every protected_kappasweep/{SRC}_kappa{KAPPA}.png : LPIPS (input-side) + ISM_src (needs
its swap). Run TWO passes then merge:
  1) protect_image env (LPIPS):    python celeba_study/eval_kappa_sweep.py --lpips
  2) instantid_faceswap env (ISM): python celeba_study/eval_kappa_sweep.py --ism
  3) either env (just reads CSVs): python celeba_study/eval_kappa_sweep.py --report
"""
import os, glob, csv, json, sys

HERE=os.path.dirname(os.path.abspath(__file__))
IN_DIR=os.path.join(HERE,"protected_kappasweep"); SWAP_DIR=os.path.join(HERE,"swaps_kappasweep")

def tags():
    out=[]
    for p in sorted(glob.glob(os.path.join(IN_DIR,"*.json"))):
        tag=os.path.basename(p)[:-5]
        rec=json.load(open(p))
        if rec.get("success"): out.append((tag,rec))
    return out

def do_lpips():
    import torch, lpips, numpy as np
    from PIL import Image
    DEV="cuda" if torch.cuda.is_available() else "cpu"
    lp=lpips.LPIPS(net='alex').to(DEV)
    rows=[]
    for tag,rec in tags():
        sid=rec["src"]
        a=Image.open(os.path.join(HERE,"sources_ffhq",f"{sid}.png")).convert("RGB")
        b=Image.open(os.path.join(IN_DIR,f"{tag}.png")).convert("RGB")
        ta=torch.from_numpy(np.asarray(a,dtype=np.float32)/255.).permute(2,0,1)[None].to(DEV)*2-1
        tb=torch.from_numpy(np.asarray(b,dtype=np.float32)/255.).permute(2,0,1)[None].to(DEV)*2-1
        with torch.no_grad(): L=float(lp(ta,tb))
        rows.append(dict(tag=tag, src=sid, kappa=rec["kappa"], tau=rec["tau"], LPIPS=round(L,5)))
        print(tag, "LPIPS=", L, flush=True)
    out=os.path.join(HERE,"results","kappasweep_lpips.csv")
    with open(out,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["tag","src","kappa","tau","LPIPS"]); w.writeheader(); w.writerows(rows)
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
    for tag,rec in tags():
        sid=rec["src"]
        sw_path=os.path.join(SWAP_DIR,f"{tag}.png")
        if not os.path.exists(sw_path): continue
        ref=emb(os.path.join(HERE,"sources_ffhq",f"{sid}.png"))
        sw=emb(sw_path)
        s=cos(sw,ref)
        rows.append(dict(tag=tag, src=sid, kappa=rec["kappa"], tau=rec["tau"],
                          ISM_src=round(s,4) if s is not None else None,
                          protected=(s is not None and s<0.30)))
        print(tag, "ISM_src=", s, flush=True)
    out=os.path.join(HERE,"results","kappasweep_ism.csv")
    with open(out,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["tag","src","kappa","tau","ISM_src","protected"]); w.writeheader(); w.writerows(rows)
    print("saved ->", out)

def do_report():
    j = {r["tag"]:r for r in csv.DictReader(open(os.path.join(HERE,"results","kappasweep_lpips.csv")))}
    try:
        i = {r["tag"]:r for r in csv.DictReader(open(os.path.join(HERE,"results","kappasweep_ism.csv")))}
    except FileNotFoundError:
        i = {}
    rows=[]
    for tag,rec in tags():
        row=dict(src=rec["src"], kappa=rec["kappa"], c=rec.get("c"), s=rec.get("s"),
                  L2=rec.get("L2"), Linf=rec.get("Linf"))
        if tag in j: row["LPIPS"]=j[tag]["LPIPS"]
        if tag in i: row["ISM_src"]=i[tag]["ISM_src"]; row["protected"]=i[tag]["protected"]
        rows.append(row)
    rows.sort(key=lambda r:(r["src"], float(r["kappa"])))
    print(f"{'src':<8}{'kappa':>7}{'s(latent)':>11}{'L2':>8}{'Linf':>8}{'LPIPS':>9}{'ISM_src':>10}{'ok':>4}")
    for r in rows:
        print(f"{r['src']:<8}{float(r['kappa']):>7.2f}{float(r['s'] or 0):>11.4f}{float(r['L2'] or 0):>8.1f}"
              f"{float(r['Linf'] or 0):>8.1f}{float(r.get('LPIPS') or 0):>9.4f}"
              f"{(r.get('ISM_src') or ''):>10}{('Y' if r.get('protected')=='True' else ('N' if 'protected' in r else '')):>4}")

if __name__=="__main__":
    if "--lpips" in sys.argv: do_lpips()
    elif "--ism" in sys.argv: do_ism()
    elif "--report" in sys.argv: do_report()
    else: print(__doc__)
