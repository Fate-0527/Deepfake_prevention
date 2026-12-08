# -*- coding: utf-8 -*-
"""tau_lo256 1군 채점 + 보호본 가시성 (계획 results/PLAN_tau256_gan_diff.md v3 Task T4).

사용: CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/comfy/bin/python -I score_lo_g1.py <접두어>
      ... score_lo_g1.py --test        골든 테스트만

1군  ISM = cos(x, G(x_adv)),  CIDR = max(0, 1 − L(x,G(x)) / L(x,G(x_adv))),  L = 1 − cos   (ICML 2026 Baek et al. 식 그대로)
     IR-SE50 = pdbench evaluate_id.py 의 load_image_as_tensor · compute_id_loss 직접 호출 (score_paper_cidr.py 와 같은 코드).
     ArcFace antelopev2(det 320, thresh 0.05, 가장 큰 얼굴)는 교차검증. 검출 실패는 NaN 으로 두고 '검출 실패'로 적는다.
     clean = 각 모델의 이 실험 clean 스왑(swaps/<m>/clean). DiffSwap·DiffFace 의 clean_r2 는 결정성 확인용으로 함께 채점한다.
가시성  소스 ↔ 보호본 PNG: L2 = ‖δ‖₂([0,1] 단위) · L∞(0~255) · PSNR · >8/255(채널 단위 비율)
        · 피부|d| = PIL 'L' 회색에서 5×5 국소σ<2 이고 60<L<230 인 화소의 채널평균 |δ|(0~255) — judgment-image 규칙
출력: <접두어>.json / <접두어>_perimage.csv — 이미 있으면 거부한다(CHECKLIST D2). 표·그리드는 report_lo.py 가 만든다.
"""
import os, sys, csv, json, math, time, hashlib
assert os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "CPU 전용: CUDA_VISIBLE_DEVICES=\"\" 로 실행"
import numpy as np, cv2, torch
from PIL import Image
from scipy.ndimage import uniform_filter

E = "/data2/deepfake/exp256"; R = f"{E}/runs/tau_lo256"
PDB = "/data2/deepfake/DeepFake_Prevention/Prevention/pdbench"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
CKPT = "/data2/deepfake/DeepFake_Prevention/Prevention/REFace/Other_dependencies/arcface/model_ir_se50.pth"
CKPT_MD5 = "ccee24aae1d3"
SID = "img00000025"
SRC = f"{E}/src256/celeba/{SID}.png"
FAMILY = {"klein9b": "DiT", "qwen2511": "DiT", "simswap": "GAN", "blendswap": "GAN", "uniface": "GAN",
          "instantid": "Diff", "diffswap": "Diff", "diffface": "Diff"}
MODELS = list(FAMILY)
CELLS = [c["tag"] for c in json.load(open(f"{R}/config.json"))["cells"]]
def swap_path(m, c): return f"{R}/swaps/{m}/{c}/{SID}.png"

# ── 인코더 (score_paper_cidr.py 와 같은 설정, CPU) ─────────────────────────
h = hashlib.md5(open(CKPT, "rb").read()).hexdigest()
if not h.startswith(CKPT_MD5): sys.exit(f"IR-SE50 체크포인트 md5 불일치: {h}")
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "map_location": "cpu"})     # GPU 저장 체크포인트를 CPU 로
sys.path.insert(0, PDB)
from evaluation import evaluate_id as EI
from evaluation.face_idloss import IDLoss
assert str(EI.DEVICE) == "cpu", EI.DEVICE
EI.arcface = IDLoss(CKPT).to(EI.DEVICE).eval()
from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05

def irse_loss(a, b): return float(EI.compute_id_loss(EI.load_image_as_tensor(a), EI.load_image_as_tensor(b)))
_arc = {}
def arc_emb(p):
    if p not in _arc:
        v = None; f = app.get(cv2.imread(p))
        if f:
            b = max(f, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            v = b.embedding / np.linalg.norm(b.embedding)
        _arc[p] = v
    return _arc[p]
def arc_cos(a, b):
    x, y = arc_emb(a), arc_emb(b)
    return float(x @ y) if (x is not None and y is not None) else float("nan")

def vis(prot, src=SRC):
    s = np.asarray(Image.open(src).convert("RGB"), np.float64)
    p = np.asarray(Image.open(prot).convert("RGB"), np.float64)
    d = p - s; ad = np.abs(d)
    g = np.asarray(Image.open(src).convert("L"), np.float64)
    m1, m2 = uniform_filter(g, 5), uniform_filter(g * g, 5)
    mask = (np.sqrt(np.maximum(m2 - m1 * m1, 0)) < 2) & (g > 60) & (g < 230)
    mse = float((d ** 2).mean())
    return {"L2": float(np.sqrt(((d / 255.) ** 2).sum())), "Linf": float(ad.max()),
            "PSNR": 10 * math.log10(255. ** 2 / max(mse, 1e-12)), "gt8": float((ad > 8).mean()),
            "skin_d": float(ad.mean(2)[mask].mean()), "skin_area": float(mask.mean())}

# ── 골든 테스트 ────────────────────────────────────────────────────────────
def test():
    ok = True
    def chk(name, cond, msg):
        nonlocal ok; print(f"  {'PASS' if cond else 'FAIL'}  {name}  {msg}"); ok &= bool(cond)
    a1 = f"{E}/runs/a1_256gan/swaps/simswap/clean/{SID}.png"
    gl, ga = 0.4537721276283264, 0.526921808719635          # results/paper_cidr_256_perimage.csv simswap,clean,img00000025
    l, c = irse_loss(SRC, a1), arc_cos(SRC, a1)
    chk("irse_loss == paper_cidr_256_perimage ±1e-4", abs(l - gl) <= 1e-4, f"{l:.6f} vs {gl:.6f} (차 {abs(l-gl):.2e})")
    # ArcFace 골든은 GPU ORT 산출이고 여기는 CPU ORT 다. 11-11 측정: simswap clean·o800e8 24장에서 CPU−GPU 차
    # 평균 +5e-6(편향 없음), |차| 중앙 4.4e-4, 최대 1.5e-3 (24장 중 19장이 1e-4 초과) → 허용치 2e-3 을 명시적으로 쓴다.
    # IR-SE50(주지표, 검출 없는 고정 크롭)은 1e-4 그대로다. 파일럿 안의 모든 칸은 같은 CPU 경로라 칸끼리 비교는 영향 없다.
    chk("arc_cos == paper_cidr_256_perimage ±2e-3 (CPU/GPU 잡음, 위 주석)", abs(c - ga) <= 2e-3,
        f"{c:.6f} vs {ga:.6f} (차 {abs(c-ga):.2e})")
    v = vis(f"{R}/out/main/V065_I065/{SID}.png")
    chk("가시성 V065_I065 = 11-11 기록(피부 0.685·면적 0.200·>8 0.18%·PSNR 43.94)",
        abs(v["skin_d"] - 0.685) < 5e-4 and abs(v["skin_area"] - 0.200) < 5e-4 and abs(v["gt8"] - 0.0018) < 5e-5
        and abs(v["PSNR"] - 43.94) < 5e-3, json.dumps({k: round(x, 4) for k, x in v.items()}))
    chk("자기 자신 가시성 = 0", vis(SRC)["Linf"] == 0 and vis(SRC)["gt8"] == 0, "")
    print("ALL PASS" if ok else "FAIL"); return ok

if "--test" in sys.argv:
    sys.exit(0 if test() else 1)
if not test(): sys.exit("골든 테스트 실패 — 채점하지 않는다")

PREFIX = sys.argv[1]
OUTS = [f"{PREFIX}.json", f"{PREFIX}_perimage.csv"]
for o in OUTS:
    if os.path.exists(o): sys.exit(f"출력이 이미 있음(덮어쓰기 거부, CHECKLIST D2): {o}")

t0 = time.time()
res, rows = {}, []
for m in MODELS:
    res[m] = {}
    pc = swap_path(m, "clean")
    if not os.path.exists(pc):
        res[m]["_status"] = "clean 없음"; print(f"[{m}] clean 없음 — 건너뜀", flush=True); continue
    Lc, Ac = irse_loss(SRC, pc), arc_cos(SRC, pc)
    res[m]["clean"] = {"irse_cos": 1 - Lc, "arc_cos": Ac, "arc_det": not math.isnan(Ac),
                       "valid_irse": 1 - Lc >= 0.322, "valid_arc": (not math.isnan(Ac)) and Ac >= 0.238}
    rows.append([m, "clean", f"{Lc:.6f}", f"{Ac:.6f}", "", ""])
    conds = (["clean_r2"] if m in ("diffswap", "diffface") else []) + CELLS
    for c in conds:
        p = swap_path(m, c)
        if not os.path.exists(p):
            res[m][c] = {"status": "없음"}; continue
        Lp, Ap = irse_loss(SRC, p), arc_cos(SRC, p)
        ci = max(0.0, 1 - Lc / Lp) if Lp != 0 else 0.0
        ca = (max(0.0, 1 - (1 - Ac) / (1 - Ap)) if Ap != 1 else 0.0) if not (math.isnan(Ap) or math.isnan(Ac)) else float("nan")
        res[m][c] = {"ism_irse": 1 - Lp, "cidr_irse": ci, "ism_arc": Ap, "cidr_arc": ca, "arc_det": not math.isnan(Ap)}
        rows.append([m, c, f"{Lp:.6f}", f"{Ap:.6f}", f"{ci:.6f}", f"{ca:.6f}"])
    print(f"[{time.time()-t0:5.0f}s] {m} 완료", flush=True)

V = {}
for c in CELLS:
    p = f"{R}/out/main/{c}/{SID}.png"
    if os.path.exists(p):
        V[c] = vis(p)
        j = json.load(open(f"{R}/out/main/{c}/{SID}.json"))
        V[c].update({k: j[k] for k in ("s_vae", "s_id", "viol", "c", "rounds_run") if k in j})
        V[c].update({"json_L2": j["L2"], "json_Linf": j["Linf"], "json_PSNR": j["PSNR"]})   # 공격이 기록한 값(양자화 전)

fam = {}
for c in CELLS:
    fam[c] = {}
    for f in ("DiT", "GAN", "Diff"):
        ms = [m for m in MODELS if FAMILY[m] == f]
        v = [res[m][c]["cidr_irse"] for m in ms if c in res.get(m, {}) and "cidr_irse" in res[m][c]]
        fam[c][f] = float(np.mean(v)) if len(v) == len(ms) else None          # 계열 모델이 모두 있을 때만
json.dump({"sid": SID, "src": SRC, "models": FAMILY, "cells": CELLS, "res": res, "vis": V, "fam_cidr_irse": fam,
           "encoder": {"irse": f"pdbench IR-SE50 {CKPT} md5 {h[:12]}", "arc": "antelopev2 det320 thr0.05 최대얼굴 CPU"},
           "made": time.strftime("%Y-%m-%d %H:%M:%S")}, open(OUTS[0], "w"), ensure_ascii=False, indent=1)
with open(OUTS[1], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "cond", "irse_loss", "arc_cos", "cidr_irse", "cidr_arc"]); w.writerows(rows)
print(f"완료 {time.time()-t0:.0f}s -> {OUTS}")
