# -*- coding: utf-8 -*-
"""Compare swap(CLEAN source) vs swap(PROTECTED source) -- isolates the causal effect of the
perturbation on the synthesis output, separate from ISM_src (which compares against the true
original identity). Two families:

  PAIRWISE (per id):  SSIM, PSNR, VIFP, FSIM  -- lower = output diverged more under protection
  SET-LEVEL (all ids at once): FID, Precision/Recall -- distributional shift between the two
                                                          output collections (Inception-v3 features)

Run (protect_image env, GPU): python celeba_study/eval_output_metrics.py
"""
import os, glob, csv
import torch
import numpy as np
from PIL import Image
import piq

HERE=os.path.dirname(os.path.abspath(__file__))
CLEAND=os.path.join(HERE,"swaps_clean"); PROTD=os.path.join(HERE,"swaps")
DEV="cuda" if torch.cuda.is_available() else "cpu"

def to_tensor(p):
    im=Image.open(p).convert("RGB")
    a=np.asarray(im,dtype=np.float32)/255.
    return torch.from_numpy(a).permute(2,0,1)[None].to(DEV)

pairs=[]
for p in sorted(glob.glob(os.path.join(CLEAND,"*_clean.png"))):
    sid=os.path.basename(p).split("_")[0]
    pp=os.path.join(PROTD,f"{sid}_plain.png")
    if os.path.exists(pp): pairs.append((sid,p,pp))
print(f"{len(pairs)} clean/protected swap pairs found", flush=True)

# ---------------- pairwise ----------------
rows=[]
for sid,cp,pp in pairs:
    x=to_tensor(cp); y=to_tensor(pp)
    with torch.no_grad():
        s=float(piq.ssim(x,y,data_range=1.0))
        ps=float(piq.psnr(x,y,data_range=1.0))
        vf=float(piq.vif_p(x,y,data_range=1.0))
        fs=float(piq.fsim(x,y,data_range=1.0))
    rows.append(dict(id=sid, SSIM_out=round(s,4), PSNR_out=round(ps,3),
                      VIFP_out=round(vf,4), FSIM_out=round(fs,4)))
    print(f"{sid}  SSIM={s:.4f}  PSNR={ps:.2f}  VIFP={vf:.4f}  FSIM={fs:.4f}", flush=True)

out=os.path.join(HERE,"results","pairwise_output_metrics.csv")
with open(out,"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["id","SSIM_out","PSNR_out","VIFP_out","FSIM_out"])
    w.writeheader(); w.writerows(rows)
if rows:
    for k in ["SSIM_out","PSNR_out","VIFP_out","FSIM_out"]:
        vals=[r[k] for r in rows]
        print(f"{k}: mean={np.mean(vals):.4f} median={np.median(vals):.4f} min={np.min(vals):.4f} max={np.max(vals):.4f}")
print(f"{len(rows)} pairs -> {out}\n")

# ---------------- set-level: FID + Precision/Recall ----------------
if len(pairs) >= 20:
    from torch.utils.data import DataLoader, Dataset
    class ImgSet(Dataset):
        def __init__(self, paths): self.paths=paths
        def __len__(self): return len(self.paths)
        def __getitem__(self, i): return {"images": to_tensor(self.paths[i])[0].cpu()}
    clean_paths=[cp for _,cp,_ in pairs]; prot_paths=[pp for _,_,pp in pairs]

    fid_metric=piq.FID()
    feat_clean=fid_metric.compute_feats(DataLoader(ImgSet(clean_paths), batch_size=8))
    feat_prot=fid_metric.compute_feats(DataLoader(ImgSet(prot_paths), batch_size=8))
    fid_val=float(fid_metric(feat_clean, feat_prot))
    print(f"FID(clean_swaps, protected_swaps) = {fid_val:.4f}  (higher = distributions diverged more)")

    pr_metric=piq.PR()
    precision, recall = pr_metric(feat_clean, feat_prot)
    print(f"Precision={float(precision):.4f}  Recall={float(recall):.4f}  "
          f"(precision: protected outputs covered by clean-output manifold; recall: reverse)")

    with open(os.path.join(HERE,"results","set_level_metrics.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["metric","value"])
        w.writerow(["FID",round(fid_val,4)])
        w.writerow(["Precision",round(float(precision),4)])
        w.writerow(["Recall",round(float(recall),4)])
else:
    print(f"only {len(pairs)} pairs -- skipping FID/PR (need >=20 for a meaningful estimate)")
