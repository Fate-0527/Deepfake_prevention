# -*- coding: utf-8 -*-
"""tau_lo256 2·3군 채점 + 스왑 재현성 확인 (계획 results/PLAN_tau256_gan_diff.md v3 Task T4).

사용: CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 /data2/cache/pipeline/envs/frscore/bin/python -I score_lo_g23.py <접두어>
      ... score_lo_g23.py --test        골든 테스트만 (v2 Task A2 의 6개)

사용자 지표 구성(11-12 확정):
  0줄  PSNR·SSIM·LPIPS·L2   소스 ↔ 보호본        — score_all.py 표 A 와 같은 정의(RGB [0,1], LPIPS alex 입력 [-1,1],
                                                   L2 = ‖δ‖₂). 골든 = results/quality_confirm20.csv τ0.65/0.65 행
  1줄  ISM·CIDR            소스 ↔ 보호본 합성    — score_lo_g1.py
  2줄  PSNR·SSIM           clean 합성 ↔ 보호본 합성 — score_all.py 표 B 그대로(크기가 다르면 보호본을 clean 크기로 PIL 리사이즈,
                                                   psnr = 10·log10(1/max(mse,1e-12)), SSIM = skimage channel_axis=2 data_range=1)
  3줄  ArcFace·VGG-Face 코사인 소스 ↔ 보호본 합성  — cos(FR(소스), FR(보호본 합성)), 낮을수록 신원이 많이 바뀐 것 (arc_sp·vgg_sp)
       FR = score_swapsim.py 그대로(ArcFace antelopev2 CPU det320 thr0.05 가장 큰 얼굴, VGG-Face deepface: bbox 1.3배 크롭
       → 224 → RGB, detector skip). clean 합성 기준 cos(arc_cc·vgg_cc)도 json·csv 에 남기지만 표·그리드에는 싣지 않는다.
       검출 실패는 None 으로 두고 표에 그대로 적는다.
재현성  GAN 4종 clean ↔ A1/A2 clean, DiffSwap·DiffFace clean ↔ clean_r2, DiT clean·V065_I065 ↔ eot_ablate 같은 칸 — max/mean |Δ|(0~255)
출력: <접두어>.json / <접두어>_perimage.csv — 이미 있으면 거부한다.
"""
import os, sys, csv, json, math, time
assert os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "CPU 전용: CUDA_VISIBLE_DEVICES=\"\" 로 실행"
import numpy as np, cv2
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

E = "/data2/deepfake/exp256"; R = f"{E}/runs/tau_lo256"; P = "/data2/deepfake/DeepFake_Prevention/Prevention"
SID = "img00000025"; SRC = f"{E}/src256/celeba/{SID}.png"
FAMILY = {"klein9b": "DiT", "qwen2511": "DiT", "simswap": "GAN", "blendswap": "GAN", "uniface": "GAN",
          "instantid": "Diff", "diffswap": "Diff", "diffface": "Diff"}
MODELS = list(FAMILY)
CELLS = [c["tag"] for c in json.load(open(f"{R}/config.json"))["cells"]]
def swap_path(m, c): return f"{R}/swaps/{m}/{c}/{SID}.png"

def load01(p): return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.
def pix_metrics(clean_png, prot_png):
    a = load01(clean_png); b = load01(prot_png); resized = False
    if a.shape != b.shape:
        b = np.asarray(Image.open(prot_png).convert("RGB").resize((a.shape[1], a.shape[0])), np.float32) / 255.
        resized = True
    mse = float(((a - b) ** 2).mean())
    return 10 * math.log10(1 / max(mse, 1e-12)), float(ssim_fn(a, b, channel_axis=2, data_range=1.0)), resized

_lp = None
def prot_quality(src_png, prot_png):
    """0줄: 소스 ↔ 보호본 PSNR·SSIM·LPIPS·L2 — score_all.py 표 A 와 같은 정의(LPIPS alex, CPU 10스레드)."""
    global _lp
    import torch
    if _lp is None:
        import lpips
        torch.set_num_threads(10)
        _lp = lpips.LPIPS(net="alex", verbose=False).eval()
    a, b = load01(src_png), load01(prot_png)
    mse = float(((a - b) ** 2).mean())
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad(): lp = float(_lp(t(a), t(b)).item())
    return {"psnr": 10 * math.log10(1 / max(mse, 1e-12)), "ssim": float(ssim_fn(a, b, channel_axis=2, data_range=1.0)),
            "lpips": lp, "l2": float(np.sqrt(((a - b) ** 2).sum())), "mse": mse}

from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root=f"{P}/Instant/InstantID-faceswap",
                   providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05
from deepface import DeepFace
DeepFace.build_model("VGG-Face")
_c = {}
def fr_embs(p):
    """(arcface, vggface) 단위벡터 — score_swapsim.embs 와 같은 절차. 얼굴이 없으면 (None, None)."""
    if p in _c: return _c[p]
    im = cv2.imread(p)
    if im is None: return _c.setdefault(p, (None, None))
    fs = app.get(im)
    if not fs: return _c.setdefault(p, (None, None))
    f = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    a = f.embedding / np.linalg.norm(f.embedding)
    x1, y1, x2, y2 = f.bbox
    cx, cy, w, h = (x1+x2)/2, (y1+y2)/2, (x2-x1)*1.3, (y2-y1)*1.3
    H, W = im.shape[:2]
    crop = im[max(0, int(cy-h/2)):min(H, int(cy+h/2)), max(0, int(cx-w/2)):min(W, int(cx+w/2))]
    v = None
    if crop.size:
        try:
            v = np.array(DeepFace.represent(img_path=cv2.resize(crop, (224, 224))[:, :, ::-1], model_name="VGG-Face",
                                            detector_backend="skip", enforce_detection=False)[0]["embedding"])
            v = v / np.linalg.norm(v)
        except Exception: v = None
    return _c.setdefault(p, (a, v))
def cos_mean(pairs):
    v = [float(a @ b) for a, b in pairs if a is not None and b is not None]
    return (float(np.mean(v)) if v else float("nan")), len(v)
def cosv(x, y): return float(x @ y) if (x is not None and y is not None) else None
def absdiff(p, q):
    a = np.asarray(Image.open(p).convert("RGB"), np.int16); b = np.asarray(Image.open(q).convert("RGB"), np.int16)
    if a.shape != b.shape: return {"shape": [list(a.shape), list(b.shape)]}
    d = np.abs(a - b); return {"max": int(d.max()), "mean": float(d.mean())}

# ── 골든 테스트 (v2 Task A2) ───────────────────────────────────────────────
def test():
    ok = True
    def chk(name, cond, msg=""):
        nonlocal ok; print(f"  {'PASS' if cond else 'FAIL'}  {name}  {msg}"); ok &= bool(cond)
    ids = [l.strip() for l in open(f"{E}/runs/eot_ablate/ids_main.txt") if l.strip()]
    A, V = [], []
    for i in ids:
        c = fr_embs(f"{E}/swaps/celeba/clean/klein9b/{i}.png"); q = fr_embs(f"{E}/runs/confirm20/swaps/klein9b/C_V065_I065/{i}.png")
        A.append((c[0], q[0])); V.append((c[1], q[1]))
    (ma, na), (mv, nv) = cos_mean(A), cos_mean(V)
    chk("swapsim_c20 klein9b C_V065_I065: ArcF 0.8500·VGG 0.9007 ±5e-4", abs(ma - 0.8500) <= 5e-4 and abs(mv - 0.9007) <= 5e-4,
        f"ArcF {ma:.4f}(n={na}) VGG {mv:.4f}(n={nv})")
    p = f"{E}/runs/a1_256gan/swaps/simswap/clean/img00000002.png"
    chk("pix_identical", pix_metrics(p, p) == (120.0, 1.0, False), str(pix_metrics(p, p)))
    from skimage.metrics import peak_signal_noise_ratio
    q = f"{E}/runs/a1_256gan/swaps/simswap/o800e8/img00000002.png"
    ps = pix_metrics(p, q)[0]; sk = peak_signal_noise_ratio(load01(p), load01(q), data_range=1.0)
    chk("pix_matches_skimage ±1e-6", abs(ps - sk) <= 1e-6, f"{ps:.8f} vs {sk:.8f} (차 {abs(ps-sk):.1e})")
    chk("pix_resize (diffswap 512 ↔ simswap 256)",
        pix_metrics(f"{E}/runs/a1_256gan/swaps/simswap/clean/img00000002.png",
                    f"{E}/runs/a2_256diff/swaps/diffswap/clean/img00000002.png")[2] is True)
    gp = "/tmp/claude-1001/-data2-deepfake-DeepFake-Prevention-Prevention/a34321e9-2586-4b51-82a8-8e823543b7c4/scratchpad/gray256.png"
    Image.new("RGB", (256, 256), (128, 128, 128)).save(gp)
    chk("no_face → (None, None)", fr_embs(gp) == (None, None))
    a = np.ones(4) / 2.
    chk("cos_mean skips None", cos_mean([(a, a), (None, a), (a, None)]) == (1.0, 1))
    # 0줄 골든: results/quality_confirm20.csv 의 'Ours τ0.65/0.65' 행(20장). 그 표의 PSNR 은 평균 MSE 로 낸 값이다(장별 평균은 45.97).
    ids20 = [l.strip() for l in open(f"{E}/runs/confirm20/ids_main.txt") if l.strip()]
    Q = [prot_quality(f"{E}/src256/celeba/{i}.png", f"{E}/runs/confirm20/out/main/C_V065_I065/{i}.png") for i in ids20]
    ps = 10 * math.log10(1 / np.mean([q["mse"] for q in Q]))
    ss, ll, l2 = (float(np.mean([q[k] for q in Q])) for k in ("ssim", "lpips", "l2"))
    chk("0줄 = quality_confirm20 τ0.65/0.65 (PSNR 45.78·SSIM 0.9858·LPIPS 0.0080·L2 2.2537, 표의 자릿수까지)",
        len(Q) == 20 and abs(ps - 45.78) < 5e-3 and abs(ss - 0.9858) < 5e-5 and abs(ll - 0.0080) < 5e-5 and abs(l2 - 2.2537) < 5e-5,
        f"PSNR {ps:.3f} SSIM {ss:.5f} LPIPS {ll:.5f} L2 {l2:.5f}")
    q = prot_quality(SRC, SRC)
    chk("0줄 자기 자신 (LPIPS 0·SSIM 1·L2 0)", abs(q["lpips"]) < 1e-9 and q["ssim"] == 1.0 and q["l2"] == 0, str(q))
    print("ALL PASS" if ok else "FAIL"); return ok

if "--test" in sys.argv:
    sys.exit(0 if test() else 1)
if not test(): sys.exit("골든 테스트 실패 — 채점하지 않는다")

PREFIX = sys.argv[1]
OUTS = [f"{PREFIX}.json", f"{PREFIX}_perimage.csv", f"{PREFIX}_prot.csv"]
for o in OUTS:
    if os.path.exists(o): sys.exit(f"출력이 이미 있음(덮어쓰기 거부, CHECKLIST D2): {o}")
t0 = time.time()
se = fr_embs(SRC)
res, rows = {}, []
for m in MODELS:
    res[m] = {}
    pc = swap_path(m, "clean")
    if not os.path.exists(pc):
        res[m]["_status"] = "clean 없음"; continue
    ce = fr_embs(pc)
    res[m]["clean"] = {"arc_sp": cosv(se[0], ce[0]), "vgg_sp": cosv(se[1], ce[1]), "det": ce[0] is not None}
    for c in (["clean_r2"] if m in ("diffswap", "diffface") else []) + CELLS:
        p = swap_path(m, c)
        if not os.path.exists(p):
            res[m][c] = {"status": "없음"}; continue
        ps, ss, rz = pix_metrics(pc, p); pe = fr_embs(p)
        r = {"psnr": ps, "ssim": ss, "resized": rz, "arc_cc": cosv(ce[0], pe[0]), "vgg_cc": cosv(ce[1], pe[1]),
             "arc_sp": cosv(se[0], pe[0]), "vgg_sp": cosv(se[1], pe[1]), "det": pe[0] is not None}
        res[m][c] = r
        rows.append([m, c] + [("" if r[k] is None else f"{r[k]:.6f}" if isinstance(r[k], float) else r[k])
                              for k in ("psnr", "ssim", "resized", "arc_cc", "vgg_cc", "arc_sp", "vgg_sp", "det")])
    print(f"[{time.time()-t0:5.0f}s] {m} 완료", flush=True)

REF = {"simswap": f"{E}/runs/a1_256gan/swaps/simswap/clean/{SID}.png",
       "blendswap": f"{E}/runs/a1_256gan/swaps/blendswap/clean/{SID}.png",
       "instantid": f"{E}/runs/a1_256gan/swaps/instantid/clean/{SID}.png",
       "uniface": f"{E}/runs/a2_256diff/swaps/uniface/clean/{SID}.png",
       "klein9b": f"{E}/runs/eot_ablate/swaps/klein9b/clean/{SID}.png",
       "qwen2511": f"{E}/runs/eot_ablate/swaps/qwen2511/clean/{SID}.png"}
rep = {}
for m in MODELS:
    pc = swap_path(m, "clean")
    if not os.path.exists(pc): continue
    if m in REF and os.path.exists(REF[m]): rep[f"{m} clean ↔ {REF[m].split('/runs/')[1]}"] = absdiff(pc, REF[m])
    if m in ("diffswap", "diffface") and os.path.exists(swap_path(m, "clean_r2")):
        rep[f"{m} clean ↔ clean_r2"] = absdiff(pc, swap_path(m, "clean_r2"))
    if m in ("klein9b", "qwen2511"):
        b = f"{E}/runs/eot_ablate/swaps/{m}/B_k4m25/{SID}.png"
        if os.path.exists(b) and os.path.exists(swap_path(m, "V065_I065")):
            rep[f"{m} V065_I065 ↔ eot_ablate B_k4m25"] = absdiff(swap_path(m, "V065_I065"), b)
PQ = {}                                             # 0줄: 소스 ↔ 보호본
for c in CELLS:
    p = f"{R}/out/main/{c}/{SID}.png"
    if os.path.exists(p): PQ[c] = prot_quality(SRC, p)
json.dump({"sid": SID, "models": FAMILY, "cells": CELLS, "res": res, "prot_q": PQ, "reproducibility": rep,
           "line3": "arc_sp·vgg_sp = cos(FR(소스), FR(보호본 합성)) — 사용자 11-12 확정. arc_cc·vgg_cc(clean 기준)는 참고로만 남김",
           "made": time.strftime("%Y-%m-%d %H:%M:%S")}, open(OUTS[0], "w"), ensure_ascii=False, indent=1)
with open(OUTS[1], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "cond", "psnr", "ssim", "resized", "arc_cc", "vgg_cc", "arc_sp", "vgg_sp", "det"]); w.writerows(rows)
with open(OUTS[2], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cond", "psnr", "ssim", "lpips", "l2"])
    w.writerows([[c, f"{q['psnr']:.4f}", f"{q['ssim']:.6f}", f"{q['lpips']:.6f}", f"{q['l2']:.6f}"] for c, q in PQ.items()])
print(json.dumps(rep, ensure_ascii=False, indent=1))
print(f"완료 {time.time()-t0:.0f}s -> {OUTS}")
