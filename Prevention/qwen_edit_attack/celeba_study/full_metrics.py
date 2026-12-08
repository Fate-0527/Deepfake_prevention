# -*- coding: utf-8 -*-
"""Full 6-metric table for the TAU sweep, per the Baek et al. (ICML 2026) protocol.
CPU-ONLY (GPUs are busy) -- set CUDA_VISIBLE_DEVICES="" before running.

Two passes then merge:
  --pixel   (protect_image env):   MSE, PSNR, SSIM, LPIPS  (+ BRISQUE if available)
  --ident   (instantid_faceswap):  ISM_clean, ISM_prot, CIDR
  --report                         merge + per-tau aggregate

Axes (do NOT mix):
  imperceptibility  x vs x_adv        MSE/PSNR/SSIM/LPIPS   want low MSE/LPIPS, high PSNR/SSIM
  identity          x vs G(x)/G(x_adv) ISM, CIDR            want low ISM_prot, high CIDR
  (extra) srcout_LPIPS  x vs G(x_adv)   the literal "원본 vs 합성결과물" reading
"""
import os, sys, csv, glob, json

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "sources_ffhq")
PROT = os.path.join(HERE, "protected_tausweep")
SWAP = os.path.join(HERE, "swaps_tausweep")
CLEAN = os.path.join(HERE, "swaps_clean")
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def tags():
    out = []
    for p in sorted(glob.glob(os.path.join(PROT, "*.json"))):
        r = json.load(open(p))
        if r.get("success"):
            out.append((os.path.basename(p)[:-5], r))   # tag like 00001_tau+0.30
    return out


def do_pixel():
    import numpy as np, torch, lpips
    from PIL import Image
    from skimage.metrics import structural_similarity as ssim
    dev = "cpu"
    lp = lpips.LPIPS(net="alex").to(dev)
    try:
        from brisque import BRISQUE
        briq = BRISQUE(url=False); has_b = True
    except Exception:
        has_b = False

    def load(p):
        return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.

    def lpips_of(a, b):
        if a.shape != b.shape:
            from PIL import Image as I
            b = np.asarray(I.fromarray((b*255).astype("uint8")).resize(
                (a.shape[1], a.shape[0]), I.LANCZOS), dtype=np.float32)/255.
        ta = torch.from_numpy(a).permute(2,0,1)[None]*2-1
        tb = torch.from_numpy(b).permute(2,0,1)[None]*2-1
        with torch.no_grad():
            return float(lp(ta.to(dev), tb.to(dev)))

    rows = []
    for tag, r in tags():
        sid = r["src"]
        x = load(os.path.join(SRC, f"{sid}.png"))
        xadv = load(os.path.join(PROT, f"{tag}.png"))
        # imperceptibility: x vs x_adv
        mse = float(((x - xadv) ** 2).mean())
        psnr = float("inf") if mse == 0 else float(10*np.log10(1.0/mse))
        ss = float(ssim(x, xadv, channel_axis=2, data_range=1.0))
        lp_imp = lpips_of(x, xadv)
        row = dict(tag=tag, src=sid, tau=r["tau"],
                   MSE=round(mse, 8), PSNR=round(psnr, 4),
                   SSIM=round(ss, 5), LPIPS_imp=round(lp_imp, 5))
        # extra: source vs swap-of-protected (the literal 원본 vs 합성결과물)
        sw = os.path.join(SWAP, f"{tag}.png")
        if os.path.exists(sw):
            row["srcout_LPIPS"] = round(lpips_of(x, load(sw)), 5)
            if has_b:
                try:
                    from PIL import Image as I
                    row["BRISQUE"] = round(float(briq.score(
                        np.asarray(I.open(sw).convert("RGB")))), 3)
                except Exception:
                    pass
        rows.append(row); print(tag, "MSE=%.6f PSNR=%.2f SSIM=%.4f LPIPS=%.4f"
                                % (mse, psnr, ss, lp_imp), flush=True)
    _w(f"{RES}/tausweep_pixel.csv", rows)


def do_ident():
    import numpy as np, cv2
    from insightface.app import FaceAnalysis
    IR = "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
    app = FaceAnalysis(name="antelopev2", root=IR,
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.05
    cache = {}

    def emb(p):
        if p in cache: return cache[p]
        v = None; im = cv2.imread(p)
        if im is not None:
            f = app.get(im)
            if f:
                v = sorted(f, key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']
        cache[p] = v; return v

    def cos(a, b):
        ea, eb = emb(a), emb(b)
        if ea is None or eb is None: return None
        return float(np.dot(ea, eb)/(np.linalg.norm(ea)*np.linalg.norm(eb)))

    rows = []
    for tag, r in tags():
        sid = r["src"]
        srcp = os.path.join(SRC, f"{sid}.png")
        ism_clean = cos(srcp, os.path.join(CLEAN, f"{sid}_clean.png"))
        ism_prot = cos(srcp, os.path.join(SWAP, f"{tag}.png"))
        cidr = None
        if ism_clean is not None and ism_prot is not None:
            denom = 1.0 - ism_prot
            cidr = max(0.0, 1.0 - (1.0 - ism_clean)/denom) if abs(denom) > 1e-9 else 0.0
        rows.append(dict(tag=tag, src=sid, tau=r["tau"],
                         ISM_clean=None if ism_clean is None else round(ism_clean,4),
                         ISM_prot=None if ism_prot is None else round(ism_prot,4),
                         CIDR=None if cidr is None else round(cidr,4)))
        print(tag, "ISM_clean=%s ISM_prot=%s CIDR=%s"
              % (ism_clean, ism_prot, cidr), flush=True)
    _w(f"{RES}/tausweep_ident.csv", rows)


def _w(path, rows):
    if not rows: print("no rows", path); return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("saved", len(rows), "->", path)


def do_report():
    def rd(p):
        try: return {(r["tag"]): r for r in csv.DictReader(open(p))}
        except FileNotFoundError: return {}
    pix = rd(f"{RES}/tausweep_pixel.csv")
    idn = rd(f"{RES}/tausweep_ident.csv")
    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(list))
    cols = ["MSE","PSNR","SSIM","LPIPS_imp","srcout_LPIPS","BRISQUE",
            "ISM_clean","ISM_prot","CIDR"]
    taus = set()
    for tag in set(pix) | set(idn):
        r = {**pix.get(tag, {}), **idn.get(tag, {})}
        try: tau = float(r["tau"])
        except (KeyError, ValueError, TypeError): continue
        taus.add(tau)
        for c in cols:
            v = r.get(c)
            try: agg[tau][c].append(float(v))
            except (TypeError, ValueError): pass
        # protection rate @0.30
        try: agg[tau]["_prot30"].append(1.0 if float(r["ISM_prot"]) < 0.30 else 0.0)
        except (KeyError, TypeError, ValueError): pass

    def m(t, c): return sum(agg[t][c])/len(agg[t][c]) if agg[t][c] else float("nan")
    print(f"\n{'tau':>6}{'n':>4}{'MSE':>9}{'PSNR':>8}{'SSIM':>8}{'LPIPSimp':>10}"
          f"{'ISMclean':>9}{'ISMprot':>9}{'CIDR':>8}{'prot<.3':>9}")
    for t in sorted(taus, reverse=True):
        n = len(agg[t]["ISM_prot"]) or len(agg[t]["MSE"])
        print(f"{t:>6.2f}{n:>4}{m(t,'MSE'):>9.5f}{m(t,'PSNR'):>8.2f}{m(t,'SSIM'):>8.4f}"
              f"{m(t,'LPIPS_imp'):>10.4f}{m(t,'ISM_clean'):>9.4f}{m(t,'ISM_prot'):>9.4f}"
              f"{m(t,'CIDR'):>8.4f}{m(t,'_prot30'):>9.2f}")
    print("\nimperceptibility: MSE low / PSNR high / SSIM high / LPIPS low = less visible")
    print("identity:         ISM_prot low, CIDR high = better protection")
    print("prot<.3 = fraction with ISM_prot < 0.30 (antelopev2 same-person threshold)")


if __name__ == "__main__":
    if "--pixel" in sys.argv: do_pixel()
    elif "--ident" in sys.argv: do_ident()
    elif "--report" in sys.argv: do_report()
    else: print(__doc__)
