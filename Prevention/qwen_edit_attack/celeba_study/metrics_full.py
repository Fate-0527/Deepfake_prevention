# -*- coding: utf-8 -*-
"""Full metric table (Baek et al. ICML 2026 protocol), parametrized by dataset.
CPU-ONLY -- run with CUDA_VISIBLE_DEVICES="" (GPUs are busy).

  SET=tausweep : 20 srcs x 7 tau, keyed off protected_tausweep/*.json
  SET=main     : the 89-image main experiment, keyed off swaps/*.png

Two passes then merge:
  --pixel  (protect_image env):  MSE PSNR SSIM LPIPS  + BRISQUE(clean & prot swap)
  --ident  (instantid env):      ISM_clean ISM_prot CIDR
  --report                       merge + aggregate

Axes:
  imperceptibility  x vs x_adv     MSE/PSNR/SSIM/LPIPS
  disruption        Gx vs Gxadv    (srcout_LPIPS = x vs Gxadv, the literal 원본vs합성)
  identity          ISM_clean/prot, CIDR = 1-(1-ISMc)/(1-ISMp) clipped at 0
  visual quality     BRISQUE on Gxadv (and Gx as baseline)
"""
import os, sys, csv, glob, json

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
SET = os.environ.get("SET", "tausweep")

if SET == "tausweep":
    SRC = os.path.join(HERE, "sources_ffhq")
    CLEAN = os.path.join(HERE, "swaps_clean")
    PROT = os.path.join(HERE, "protected_tausweep")
    SWAP = os.path.join(HERE, "swaps_tausweep")
    OUTTAG = "tausweep"
elif SET == "main":
    SRC = os.path.join(HERE, "sources_ffhq")
    CLEAN = os.path.join(HERE, "swaps_clean")
    PROT = os.path.join(HERE, "protected")
    SWAP = os.path.join(HERE, "swaps")
    OUTTAG = "main"
elif SET == "celebahq":
    # CelebA-HQ face-swap (Exp 3, TAU=0.25): x_adv=protected_celebahq_qwen/{sid}_qwen.png
    SRC = os.path.join(HERE, "sources_celebahq")
    CLEAN = os.path.join(HERE, "swaps_celebahq_clean")
    PROT = os.path.join(HERE, "protected_celebahq_qwen")
    SWAP = os.path.join(HERE, "swaps_celebahq_prot")
    OUTTAG = "celebahq"; SUFFIX = "_qwen"
elif SET == "celebahq_t010":
    # our method @ TAU=0.10 (main): protected_celebahq_qwen_t010/{sid}_qwen.png
    SRC = os.path.join(HERE, "sources_celebahq")
    CLEAN = os.path.join(HERE, "swaps_celebahq_clean")
    PROT = os.path.join(HERE, "protected_celebahq_qwen_t010")
    SWAP = os.path.join(HERE, "swaps_celebahq_prot_t010")
    OUTTAG = "celebahq_t010"; SUFFIX = "_qwen"
elif SET == "celebahq_arcface":
    # baseline: ArcFace ID-embedding attack (NullSwap/Anti-Forgery paradigm)
    # x_adv=protected_celebahq_arcface/{sid}_arcface.png, Gxadv=swaps_celebahq_arcface
    SRC = os.path.join(HERE, "sources_celebahq")
    CLEAN = os.path.join(HERE, "swaps_celebahq_clean")
    PROT = os.path.join(HERE, "protected_celebahq_arcface")
    SWAP = os.path.join(HERE, "swaps_celebahq_arcface")
    OUTTAG = "celebahq_arcface"; SUFFIX = "_arcface"
else:
    raise SystemExit("SET must be tausweep|main|celebahq|celebahq_t010|celebahq_arcface")


def jobs():
    """Yield dicts with all paths + the attack json record."""
    out = []
    if SET == "tausweep":
        for p in sorted(glob.glob(os.path.join(PROT, "*.json"))):
            r = json.load(open(p))
            if not r.get("success"):
                continue
            tag = os.path.basename(p)[:-5]           # 00001_tau+0.30
            sid = r["src"]
            out.append(dict(tag=tag, src=sid, rec=r,
                            x=f"{SRC}/{sid}.png",
                            x_adv=f"{PROT}/{tag}.png",
                            Gxadv=f"{SWAP}/{tag}.png",
                            Gx=f"{CLEAN}/{sid}_clean.png"))
    elif SET == "main":  # key off the 89 swaps
        for sw in sorted(glob.glob(os.path.join(SWAP, "*_plain.png"))):
            sid = os.path.basename(sw)[:-len("_plain.png")]
            jp = f"{PROT}/{sid}_plain.json"
            rec = json.load(open(jp)) if os.path.exists(jp) else {}
            out.append(dict(tag=f"{sid}_plain", src=sid, rec=rec,
                            x=f"{SRC}/{sid}.png",
                            x_adv=f"{PROT}/{sid}_plain.png",
                            Gxadv=sw,
                            Gx=f"{CLEAN}/{sid}_clean.png"))
    else:  # celebahq family: key off protected swaps (Gxadv); {sid}.png swap, {sid}{SUFFIX} protected
        for sw in sorted(glob.glob(os.path.join(SWAP, "*.png"))):
            sid = os.path.basename(sw)[:-len(".png")]
            jp = f"{PROT}/{sid}{SUFFIX}.json"
            rec = json.load(open(jp)) if os.path.exists(jp) else {}
            out.append(dict(tag=sid, src=sid, rec=rec,
                            x=f"{SRC}/{sid}.png",
                            x_adv=f"{PROT}/{sid}{SUFFIX}.png",
                            Gxadv=sw,
                            Gx=f"{CLEAN}/{sid}.png"))
    return out


def _w(path, rows):
    if not rows:
        print("no rows", path); return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("saved", len(rows), "->", path)


def do_pixel():
    import numpy as np, torch, lpips, piq
    from PIL import Image
    from skimage.metrics import structural_similarity as ssim
    lp = lpips.LPIPS(net="alex").to("cpu")

    def load(p):
        return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.

    def to_t(a):
        return torch.from_numpy(a).permute(2, 0, 1)[None]

    def lpips_of(a, b):
        if a.shape != b.shape:
            from PIL import Image as I
            b = np.asarray(I.fromarray((b*255).astype("uint8")).resize(
                (a.shape[1], a.shape[0]), I.LANCZOS), dtype=np.float32)/255.
        with torch.no_grad():
            return float(lp(to_t(a)*2-1, to_t(b)*2-1))

    def brisque_of(a):
        with torch.no_grad():
            return float(piq.brisque(to_t(a).clamp(0, 1), data_range=1.0))

    rows = []
    for j in jobs():
        if not (os.path.exists(j["x"]) and os.path.exists(j["x_adv"])):
            continue
        x, xadv = load(j["x"]), load(j["x_adv"])
        mse = float(((x - xadv) ** 2).mean())
        psnr = float("inf") if mse == 0 else float(10*np.log10(1.0/mse))
        row = dict(tag=j["tag"], src=j["src"], tau=j["rec"].get("tau"),
                   MSE=round(mse, 8), PSNR=round(psnr, 4),
                   SSIM=round(float(ssim(x, xadv, channel_axis=2, data_range=1.0)), 5),
                   LPIPS_imp=round(lpips_of(x, xadv), 5))
        if os.path.exists(j["Gxadv"]):
            g = load(j["Gxadv"])
            row["srcout_LPIPS"] = round(lpips_of(x, g), 5)
            row["BRISQUE_prot"] = round(brisque_of(g), 3)
        if os.path.exists(j["Gx"]):
            row["BRISQUE_clean"] = round(brisque_of(load(j["Gx"])), 3)
        rows.append(row)
        print(j["tag"], "MSE=%.6f PSNR=%.2f SSIM=%.4f LPIPS=%.4f B_prot=%s"
              % (mse, psnr, row["SSIM"], row["LPIPS_imp"], row.get("BRISQUE_prot")),
              flush=True)
    _w(f"{RES}/{OUTTAG}_pixel.csv", rows)


def do_ident():
    import numpy as np, cv2
    from insightface.app import FaceAnalysis
    IR = "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
    app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"])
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
    for j in jobs():
        ic = cos(j["x"], j["Gx"])
        ip = cos(j["x"], j["Gxadv"])
        cidr = None
        if ic is not None and ip is not None:
            d = 1.0 - ip
            cidr = max(0.0, 1.0 - (1.0 - ic)/d) if abs(d) > 1e-9 else 0.0
        rows.append(dict(tag=j["tag"], src=j["src"], tau=j["rec"].get("tau"),
                         ISM_clean=None if ic is None else round(ic, 4),
                         ISM_prot=None if ip is None else round(ip, 4),
                         CIDR=None if cidr is None else round(cidr, 4)))
        print(j["tag"], "ISMc=%s ISMp=%s CIDR=%s" % (ic, ip, cidr), flush=True)
    _w(f"{RES}/{OUTTAG}_ident.csv", rows)


def do_report():
    def rd(p):
        try: return {r["tag"]: r for r in csv.DictReader(open(p))}
        except FileNotFoundError: return {}
    pix = rd(f"{RES}/{OUTTAG}_pixel.csv")
    idn = rd(f"{RES}/{OUTTAG}_ident.csv")
    tags = set(pix) | set(idn)
    if not tags:
        print("nothing to report"); return

    def fnum(d, k):
        try: return float(d.get(k))
        except (TypeError, ValueError, AttributeError): return None

    cols = ["MSE","PSNR","SSIM","LPIPS_imp","srcout_LPIPS","BRISQUE_clean",
            "BRISQUE_prot","ISM_clean","ISM_prot","CIDR"]

    if SET == "main" or SET.startswith("celebahq"):
        # single aggregate over the whole set
        acc = {c: [] for c in cols}; prot30 = []
        for t in tags:
            r = {**pix.get(t, {}), **idn.get(t, {})}
            for c in cols:
                v = fnum(r, c)
                if v is not None: acc[c].append(v)
            ip = fnum(r, "ISM_prot")
            if ip is not None: prot30.append(1.0 if ip < 0.30 else 0.0)
        n = len(tags)
        mean = lambda c: (sum(acc[c])/len(acc[c])) if acc[c] else float("nan")
        import statistics as st
        med = lambda c: st.median(acc[c]) if acc[c] else float("nan")
        print(f"\n=== {OUTTAG.upper()} EXPERIMENT, n={n} ===")
        print(f"{'metric':<14}{'mean':>10}{'median':>10}{'min':>10}{'max':>10}")
        for c in cols:
            if acc[c]:
                print(f"{c:<14}{mean(c):>10.4f}{med(c):>10.4f}"
                      f"{min(acc[c]):>10.4f}{max(acc[c]):>10.4f}")
        if prot30:
            print(f"\nprotection rate (ISM_prot<0.30): {sum(prot30)/len(prot30):.3f} "
                  f"({int(sum(prot30))}/{len(prot30)})")
        # effective set = sources whose CLEAN swap actually transferred identity (ISM_clean>=0.30);
        # CIDR is only meaningful there (Baek et al.). Report N_eff and CIDR over that set.
        eff_cidr = []; eff_n = 0; eff_prot30 = []
        for t in tags:
            r = {**pix.get(t, {}), **idn.get(t, {})}
            ic = fnum(r, "ISM_clean"); cd = fnum(r, "CIDR"); ip = fnum(r, "ISM_prot")
            if ic is not None and ic >= 0.30:
                eff_n += 1
                if cd is not None: eff_cidr.append(cd)
                if ip is not None: eff_prot30.append(1.0 if ip < 0.30 else 0.0)
        print(f"\neffective N (ISM_clean>=0.30): {eff_n}/{n}")
        if eff_cidr:
            import statistics as _st
            print(f"CIDR over effective set: mean={sum(eff_cidr)/len(eff_cidr):.4f} "
                  f"median={_st.median(eff_cidr):.4f} (n={len(eff_cidr)})")
        if eff_prot30:
            print(f"protection rate over effective set (ISM_prot<0.30): "
                  f"{sum(eff_prot30)/len(eff_prot30):.3f} "
                  f"({int(sum(eff_prot30))}/{len(eff_prot30)})")
    else:
        from collections import defaultdict
        agg = defaultdict(lambda: defaultdict(list))
        for t in tags:
            r = {**pix.get(t, {}), **idn.get(t, {})}
            tau = fnum(r, "tau")
            if tau is None: continue
            for c in cols:
                v = fnum(r, c)
                if v is not None: agg[tau][c].append(v)
            ip = fnum(r, "ISM_prot")
            if ip is not None: agg[tau]["_p30"].append(1.0 if ip < 0.30 else 0.0)
        m = lambda t, c: sum(agg[t][c])/len(agg[t][c]) if agg[t][c] else float("nan")
        print(f"\n{'tau':>6}{'n':>4}{'MSE':>9}{'PSNR':>7}{'SSIM':>7}{'LPIMP':>7}"
              f"{'Bclean':>8}{'Bprot':>8}{'ISMcl':>7}{'ISMpr':>7}{'CIDR':>7}{'p<.3':>6}")
        for t in sorted(agg, reverse=True):
            n = len(agg[t]["ISM_prot"]) or len(agg[t]["MSE"])
            print(f"{t:>6.2f}{n:>4}{m(t,'MSE'):>9.5f}{m(t,'PSNR'):>7.2f}{m(t,'SSIM'):>7.3f}"
                  f"{m(t,'LPIPS_imp'):>7.3f}{m(t,'BRISQUE_clean'):>8.2f}{m(t,'BRISQUE_prot'):>8.2f}"
                  f"{m(t,'ISM_clean'):>7.3f}{m(t,'ISM_prot'):>7.3f}{m(t,'CIDR'):>7.3f}{m(t,'_p30'):>6.2f}")


if __name__ == "__main__":
    if "--pixel" in sys.argv: do_pixel()
    elif "--ident" in sys.argv: do_ident()
    elif "--report" in sys.argv: do_report()
    else: print(__doc__)
