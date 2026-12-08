# -*- coding: utf-8 -*-
"""vmid256_n20 채점 — vmid256_p1/score_vm.py 복사본(지표 정의·코드 그대로). 바뀐 것: 런 경로, 20장.
   [vmid256_p1 설명] fxid256_n6/score_fi.py 복사본. 바뀐 것: 런 경로, 조건 8칸(VAE × 마스크 × 신원 인코더), DiT 에 qwen2509 추가.
   10모델 × 20장. clean 합성은 T5·t5fill 사본(provenance_copies.tsv).
   report 는 이 파일이 아니라 report_t5.py 가 한다(PSR·짝지은 ΔISM CI 포함).

원본 설명:

  줄  지표                    비교 대상                 정의
  0   PSNR·SSIM·LPIPS·L2      소스 ↔ 보호본             score_all.py 표 A: RGB [0,1], LPIPS alex(입력 [-1,1]), L2 = ‖δ‖₂,
                                                       집계 PSNR = 10·log10(1/평균 MSE), SSIM·LPIPS·L2 는 장별 평균. L∞ 는 보조
  1   ISM·CIDR (IR-SE50)      소스 ↔ 보호본 합성        ICML 2026 Baek et al. 그대로 — pdbench evaluate_id.py 의
                                                       load_image_as_tensor·compute_id_loss 직접 호출, CIDR = 장별 max(0, 1−Lc/Lp) 평균,
                                                       ISM = 장별 cos 평균, 필터 없음 (score_paper_cidr.py 와 같은 코드)
  2   PSNR·SSIM               clean 합성 ↔ 보호본 합성  score_all.py 표 B: 장별 PSNR = 10·log10(1/max(mse,1e-12)) 의 평균, SSIM 장별 평균
                                                       (skimage channel_axis=2 data_range=1). 크기가 다르면 보호본을 clean 크기로 리사이즈
  3   ArcFace·VGG-Face 코사인 소스 ↔ 보호본 합성        score_swapsim.py 절차: antelopev2 det320 thr0.05 가장 큰 얼굴 / VGG-Face(deepface)
                                                       bbox 1.3배 크롭 → 224 → RGB, detector skip. 검출 실패 장은 그 칸에서 빼고 n 병기
  모두 CPU. 결측 장(diffswap/init 의 img00000070 — Initiative 보호본에서 DiffSwap 소스 검출 실패)은 그 칸에서만 빠지고
  n 을 적는다. 논문 evaluate_id 도 출력이 없는 장을 건너뛴다.

사용 (env frscore, CPU 전용):
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 /data2/cache/pipeline/envs/frscore/bin/python -I score_matrix256.py test
  ... score_matrix256.py swap <out.csv> <model>      1·2·3줄 장별 원값 (모델 하나, 10조건 × 200장)
  ... score_matrix256.py prot <out.csv>              0줄 장별 원값 (9기법 × 200장)
  ... score_matrix256.py report <접두어> <csv...>     표(<접두어>.md)·집계(<접두어>.json) + 11-10 채점과 대조
  스레드 수 = 환경변수 SCORE_THREADS (기본 3; torch·TF·ORT 모두). 출력이 이미 있으면 거부한다(CHECKLIST D2).
"""
import os, sys, csv, json, math, time, hashlib
assert os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "CPU 전용: CUDA_VISIBLE_DEVICES=\"\" 로 실행"
import numpy as np

E = "/data2/deepfake/exp256"
P = "/data2/deepfake/DeepFake_Prevention/Prevention"
PDB = f"{P}/pdbench"
IR = f"{P}/Instant/InstantID-faceswap"
CKPT = f"{P}/REFace/Other_dependencies/arcface/model_ir_se50.pth"
CKPT_MD5 = "ccee24aae1d3"
PAIRS = f"{E}/csv/clean_celeba.csv"
T = int(os.environ.get("SCORE_THREADS", "3"))

# 계열 → 모델 (표 열 순서). 계열 구분은 tau_lo256 채점기와 같다.
FAMILY = {"GAN": ["simswap", "blendswap", "uniface"],
          "Diff": ["instantid", "diffswap", "diffface"],
          "DiT": ["qwen2509", "qwen2511", "klein4b", "klein9b"]}
MODELS = [m for f in FAMILY.values() for m in f]
A1, A2 = f"{E}/runs/a1_256gan/swaps", f"{E}/runs/a2_256diff/swaps"
RUN = f"{E}/runs/vmid256_n20"
SWAP = {m: f"{RUN}/swaps/{m}/{{c}}/{{i}}.png" for m in MODELS}
METH = [("QMR", "Qwen VAE τ.35 · 마스크 · r50 τ_id −.40"), ("QMI", "Qwen VAE τ.35 · 마스크 · IRSE-101 τ_id −.40"),
        ("QNR", "Qwen VAE τ.35 · 마스크 해제 · r50 τ_id −.40"), ("QNI", "Qwen VAE τ.35 · 마스크 해제 · IRSE-101 τ_id −.40"),
        ("FMR", "FLUX VAE τ.10 · 마스크 · r50 τ_id −.40"), ("FMI", "FLUX VAE τ.10 · 마스크 · IRSE-101 τ_id −.40"),
        ("FNR", "FLUX VAE τ.10 · 마스크 해제 · r50 τ_id −.40"), ("FNI", "FLUX VAE τ.10 · 마스크 해제 · IRSE-101 τ_id −.40")]
CONDS = ["clean"] + [g for g, _ in METH]
LAB = dict(METH, clean="(clean, 보호 없음)")

ids = [l.strip() for l in open(f"{RUN}/ids_main.txt") if l.strip()]
assert len(ids) == 20 and len(set(ids)) == 20, len(ids)
assert set(ids) <= {r[0].strip() for r in list(csv.reader(open(PAIRS)))[1:]}
SRC = {i: f"{E}/src256/celeba/{i}.png" for i in ids}
PROT = lambda g, i: f"{RUN}/out/main/{g}/{i}.png"

MODE = sys.argv[1] if len(sys.argv) > 1 else ""
if MODE not in ("test", "swap", "prot", "report"):
    sys.exit(__doc__)

def refuse(*outs):
    for o in outs:
        if os.path.exists(o) or os.path.exists(o + ".part"):
            sys.exit(f"출력이 이미 있음(덮어쓰기 거부, CHECKLIST D2): {o}")

# ════════════════════════════════════════════════════════════════════════════
#  report — 장별 CSV 만 읽는다 (모델 로드 없음)
# ════════════════════════════════════════════════════════════════════════════
if MODE == "report":
    PREFIX, ins = sys.argv[2], sys.argv[3:]
    refuse(f"{PREFIX}.md", f"{PREFIX}.json")
    S, Q = {}, {}                                   # S[(m,c,i)] = row, Q[(g,i)] = row
    for f in ins:
        for r in csv.DictReader(open(f)):
            if "model" in r: S[(r["model"], r["cond"], r["id"])] = r
            else: Q[(r["cond"], r["id"])] = r
    fl = lambda x: float(x) if x not in ("", None) else float("nan")

    agg = {}                                        # agg[m][c] = {...}
    for m in MODELS:
        agg[m] = {}
        for c in CONDS:
            R = [S[(m, c, i)] for i in ids if (m, c, i) in S and S[(m, c, i)]["exists"] == "1"]
            d = {"n": len(R)}
            if not R:
                agg[m][c] = d; continue
            L = np.array([fl(r["irse_loss"]) for r in R])
            d["ism"] = float(np.mean(1 - L))
            arc = np.array([fl(r["arc_sp"]) for r in R]); vgg = np.array([fl(r["vgg_sp"]) for r in R])
            d["arc"], d["n_arc"] = float(np.nanmean(arc)), int(np.sum(~np.isnan(arc)))
            d["vgg"], d["n_vgg"] = float(np.nanmean(vgg)), int(np.sum(~np.isnan(vgg)))
            if c != "clean":
                cid = []
                for r in R:
                    k = (m, "clean", r["id"])
                    if k not in S or S[k]["exists"] != "1": continue
                    org_id, adv_id = fl(S[k]["irse_loss"]), fl(r["irse_loss"])
                    cid.append(max(0, 1 - org_id / adv_id) if adv_id != 0 else 0)      # evaluate_id.py:157
                d["cidr"], d["n_cidr"] = float(np.mean(cid)), len(cid)
                d["psnr"] = float(np.mean([fl(r["psnr_cc"]) for r in R]))
                d["ssim"] = float(np.mean([fl(r["ssim_cc"]) for r in R]))
                d["n_resized"] = int(sum(r["resized"] == "1" for r in R))
            agg[m][c] = d
    qual = {}
    for g, _ in METH:
        R = [Q[(g, i)] for i in ids if (g, i) in Q]
        if not R: continue
        qual[g] = {"n": len(R), "psnr": 10 * math.log10(1 / np.mean([fl(r["mse"]) for r in R])),
                   "ssim": float(np.mean([fl(r["ssim"]) for r in R])), "lpips": float(np.mean([fl(r["lpips"]) for r in R])),
                   "l2": float(np.mean([fl(r["l2"]) for r in R])), "linf": float(max(fl(r["linf"]) for r in R)),
                   "linf_med": float(np.median([fl(r["linf"]) for r in R]))}

    # 11-10 채점(results/paper_cidr_256_perimage.csv, GPU ORT)과 같은 장 대조 — IR-SE50 은 1e-4, ArcFace 는 CPU/GPU 잡음 2e-3
    old = {(r["model"], r["cond"], r["id"]): r for r in csv.DictReader(open(f"{E}/results/paper_cidr_256_perimage.csv"))}
    com = [k for k in old if k in S and S[k]["exists"] == "1"]
    di = [abs(fl(old[k]["irse_loss"]) - fl(S[k]["irse_loss"])) for k in com]
    da = [abs(fl(old[k]["arc_cos"]) - fl(S[k]["arc_sp"])) for k in com
          if not (math.isnan(fl(old[k]["arc_cos"])) or math.isnan(fl(S[k]["arc_sp"])))]
    xchk = {"n": len(com), "irse_max": max(di) if di else None, "irse_med": float(np.median(di)) if di else None,
            "irse_p99": float(np.percentile(di, 99)) if di else None, "arc_max": max(da) if da else None,
            "arc_med": float(np.median(da)) if da else None,
            "arc_det_mismatch": sum(math.isnan(fl(old[k]["arc_cos"])) != math.isnan(fl(S[k]["arc_sp"])) for k in com)}

    L = []
    def s(x=""): L.append(x)
    def avg(vals): return float(np.mean(vals)) if vals else float("nan")
    def table(title, key, prec, rows_conds, note=""):
        s(f"### {title}");
        if note: s(note)
        s()
        s("| 기법 | " + " | ".join(MODELS) + " | GAN | Diff | DiT | 전체 |")
        s("|---|" + "---:|" * (len(MODELS) + 4))
        for c in rows_conds:
            cells, fam = [], {}
            for m in MODELS:
                v = agg[m][c].get(key)
                cells.append("—" if v is None else f"{v:.{prec}f}")
            for f, ms in FAMILY.items():
                vs = [agg[m][c][key] for m in ms if key in agg[m][c]]
                fam[f] = avg(vs) if len(vs) == len(ms) else None
            allv = [agg[m][c][key] for m in MODELS if key in agg[m][c]]
            tot = avg(allv) if len(allv) == len(MODELS) else None
            lab = LAB[c] if c != "clean" else "*clean (보호 없음)*"
            s(f"| {lab} | " + " | ".join(cells) + " | " +
              " | ".join("—" if fam[f] is None else f"**{fam[f]:.{prec}f}**" for f in FAMILY) +
              " | " + ("—" if tot is None else f"**{tot:.{prec}f}**") + " |")
        s()

    s("# 256 커버리지 행렬 — 지표 0~3줄")
    s()
    s(f"정본 200쌍(`csv/clean_celeba.csv`, CelebA-HQ 앞200 ↔ 뒤200 역순 1:1) · 256 · 10개 합성 모델 × 9개 방어 · "
      f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 채점기 `score_matrix256.py` (CPU)")
    s()
    s("| 줄 | 지표 | 비교 대상 | 좋은 방향(방어 관점) |")
    s("|---|---|---|---|")
    s("| 0 | PSNR · SSIM · LPIPS · L2 | 소스 vs 보호본 | PSNR·SSIM ↑, LPIPS·L2 ↓ (비가시성) |")
    s("| 1 | ISM · CIDR (IR-SE50) | 소스 ↔ 보호본 합성 | ISM ↓, CIDR ↑ |")
    s("| 2 | PSNR · SSIM | clean 합성 ↔ 보호본 합성 | 낮을수록 합성이 많이 교란됨 |")
    s("| 3 | ArcFace · VGG-Face 코사인 | 소스 ↔ 보호본 합성 | ↓ |")
    s()
    s("계열 평균·전체 평균 = 모델별 값의 단순 평균(모델 가중 동일). 모든 칸이 같은 200쌍이다(예외는 아래 n 표).")
    s()
    s("## 0줄 — 보호본 화질 (소스 vs 보호본)")
    s()
    s("| 기법 | n | PSNR ↑ | SSIM ↑ | LPIPS ↓ | L2 ↓ | L∞ 최대 / 중앙 (0~255) |")
    s("|---|---:|---:|---:|---:|---:|---:|")
    for g, lab in METH:
        if g in qual:
            q = qual[g]
            s(f"| {lab} | {q['n']} | {q['psnr']:.2f} | {q['ssim']:.4f} | {q['lpips']:.4f} | {q['l2']:.3f} | "
              f"{q['linf']:.0f} / {q['linf_med']:.0f} |")
    s()
    s("PSNR = 10·log10(1/평균 MSE)(score_all 표 A 관례), 나머지는 장별 평균. L2 = ‖δ‖₂ (RGB [0,1], 256×256×3).")
    s()
    s("## 1줄 — ISM · CIDR (IR-SE50, 소스 ↔ 보호본 합성)")
    s()
    table("CIDR ↑ (논문 정의)", "cidr", 3, [g for g, _ in METH])
    table("ISM ↓", "ism", 3, CONDS)
    s("## 2줄 — 합성 교란 (clean 합성 ↔ 보호본 합성)")
    s()
    table("PSNR (dB) — 낮을수록 교란 큼", "psnr", 2, [g for g, _ in METH],
          "장별 PSNR 의 평균(score_all 표 B 관례).")
    table("SSIM — 낮을수록 교란 큼", "ssim", 3, [g for g, _ in METH])
    s("## 3줄 — 소스 신원 코사인 (소스 ↔ 보호본 합성)")
    s()
    table("ArcFace (antelopev2) ↓", "arc", 3, CONDS)
    table("VGG-Face (deepface) ↓", "vgg", 3, CONDS)
    s("## 표본 수")
    s()
    short = [(m, c, agg[m][c]["n"]) for m in MODELS for c in CONDS if agg[m][c]["n"] < len(ids)]
    s("- 합성 결측: " + (", ".join(f"{m}/{c} n={n}" for m, c, n in short) if short else "없음"))
    nd = [(m, c, agg[m][c].get("n_arc"), agg[m][c].get("n_vgg")) for m in MODELS for c in CONDS
          if agg[m][c]["n"] and (agg[m][c].get("n_arc", 0) < agg[m][c]["n"] or agg[m][c].get("n_vgg", 0) < agg[m][c]["n"])]
    s("- 3줄 얼굴 검출 실패로 빠진 칸(ArcFace n / VGG n): " +
      (", ".join(f"{m}/{c} {a}/{v}" for m, c, a, v in nd) if nd else "없음"))
    rz = [(m, c, agg[m][c]["n_resized"]) for m in MODELS for c, _ in METH if agg[m][c].get("n_resized")]
    s("- 2줄 크기 불일치로 리사이즈한 장: " + (", ".join(f"{m}/{c} {k}" for m, c, k in rz) if rz else "없음"))
    s()
    s("## 11-10 채점과 대조 (`results/paper_cidr_256_perimage.csv`, 같은 장)")
    s()
    s(f"- 공통 장 {xchk['n']}개 · IR-SE50 loss |차| 중앙 {xchk['irse_med']:.1e} · 99% {xchk['irse_p99']:.1e} · 최대 {xchk['irse_max']:.1e} "
      f"(11-10 은 GPU, 이번은 CPU. 표의 소수 셋째 자리에 영향 없는 크기)"
      if xchk["irse_max"] is not None else "- 공통 장 없음")
    if xchk["arc_max"] is not None:
        s(f"- ArcFace cos |차| 중앙 {xchk['arc_med']:.1e} · 최대 {xchk['arc_max']:.1e} · 검출 여부 불일치 {xchk['arc_det_mismatch']}장 "
          f"(11-10 은 GPU ORT, 이번은 CPU ORT — 장치 잡음 2e-3 실측)")
    s()
    open(f"{PREFIX}.md", "w").write("\n".join(L) + "\n")
    json.dump({"models": MODELS, "family": FAMILY, "conds": CONDS, "agg": agg, "qual": qual, "xcheck_1110": xchk,
               "inputs": ins, "made": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(f"{PREFIX}.json", "w"), ensure_ascii=False, indent=1)
    print("\n".join(L)); print(f"-> {PREFIX}.md / .json")
    sys.exit(0)

# ════════════════════════════════════════════════════════════════════════════
#  모델 로드 (test · swap · prot)
# ════════════════════════════════════════════════════════════════════════════
import cv2, torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
torch.set_num_threads(T)
cv2.setNumThreads(1)

def load01(p): return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.
def pix_metrics(clean_png, prot_png):
    """2줄 — score_all 표 B 그대로."""
    a = load01(clean_png); b = load01(prot_png); resized = False
    if a.shape != b.shape:
        b = np.asarray(Image.open(prot_png).convert("RGB").resize((a.shape[1], a.shape[0])), np.float32) / 255.
        resized = True
    mse = float(((a - b) ** 2).mean())
    return 10 * math.log10(1 / max(mse, 1e-12)), float(ssim_fn(a, b, channel_axis=2, data_range=1.0)), resized, mse

_lp = None
def prot_quality(src_png, prot_png):
    """0줄 — score_all 표 A 와 같은 정의(LPIPS alex)."""
    global _lp
    if _lp is None:
        import lpips
        _lp = lpips.LPIPS(net="alex", verbose=False).eval()
    a, b = load01(src_png), load01(prot_png)
    mse = float(((a - b) ** 2).mean())
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad(): lp = float(_lp(t(a), t(b)).item())
    return {"psnr": 10 * math.log10(1 / max(mse, 1e-12)), "ssim": float(ssim_fn(a, b, channel_axis=2, data_range=1.0)),
            "lpips": lp, "l2": float(np.sqrt(((a - b) ** 2).sum())), "mse": mse,
            "linf": float(np.abs(np.asarray(Image.open(prot_png).convert("RGB"), np.int16)
                                 - np.asarray(Image.open(src_png).convert("RGB"), np.int16)).max())}

if MODE != "prot":
    # ── 1줄 IR-SE50 (pdbench, CPU) ──
    h = hashlib.md5(open(CKPT, "rb").read()).hexdigest()
    if not h.startswith(CKPT_MD5): sys.exit(f"IR-SE50 체크포인트 md5 불일치: {h}")
    _tl = torch.load
    torch.load = lambda *a, **k: _tl(*a, **{**k, "map_location": "cpu"})     # GPU 저장 체크포인트를 CPU 로
    sys.path.insert(0, PDB)
    from evaluation import evaluate_id as EI
    from evaluation.face_idloss import IDLoss
    assert str(EI.DEVICE) == "cpu", EI.DEVICE
    EI.arcface = IDLoss(CKPT).to(EI.DEVICE).eval()
    torch.load = _tl
    _st = {}
    def irse_loss(src_png, p):
        if src_png not in _st: _st[src_png] = EI.load_image_as_tensor(src_png)
        return float(EI.compute_id_loss(_st[src_png], EI.load_image_as_tensor(p)))

    # ── 3줄 FR (score_swapsim 절차, CPU) ──
    from deepface import DeepFace                  # 먼저: DeepFace.py 가 TF_USE_LEGACY_KERAS=1 을 TF 로드 전에 건다
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(T); tf.config.threading.set_inter_op_parallelism_threads(1)
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = T; so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")       # 병렬 실행 시 바쁜 대기로 코어를 뺏지 않게
    # insightface model_zoo.get_model 은 providers 외 인자(sess_options)를 버린다 → ORT 기본 스레드(물리 코어 수)가
    # 전 코어에 친화도를 걸어 taskset 을 벗어난다(11-12 실측: 3코어 지정에 ~11코어 사용). 세션 생성만 감싸 so 를 넣는다.
    import insightface.model_zoo.model_zoo as _MZ
    _pis = _MZ.PickableInferenceSession.__init__
    def _pis_init(self, model_path, **kw):
        kw.setdefault("sess_options", so); _pis(self, model_path, **kw)
    _MZ.PickableInferenceSession.__init__ = _pis_init
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "recognition"])
    for _m in app.models.values():
        _o = _m.session.get_session_options()
        assert _o.intra_op_num_threads == T, (_m.taskname, _o.intra_op_num_threads)
    app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05
    from deepface import DeepFace
    DeepFace.build_model("VGG-Face")
    _c = {}
    def fr_embs(p):
        """(arcface, vggface) 단위벡터 — score_swapsim.embs / score_lo_g23.fr_embs 와 같은 절차. 얼굴이 없으면 (None, None)."""
        if p in _c: return _c[p]
        im = cv2.imread(p)
        if im is None: return _c.setdefault(p, (None, None))
        fs = app.get(im)
        if not fs: return _c.setdefault(p, (None, None))
        f = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
        a = f.embedding / np.linalg.norm(f.embedding)
        x1, y1, x2, y2 = f.bbox
        cx, cy, w, hh = (x1+x2)/2, (y1+y2)/2, (x2-x1)*1.3, (y2-y1)*1.3
        H, W = im.shape[:2]
        crop = im[max(0, int(cy-hh/2)):min(H, int(cy+hh/2)), max(0, int(cx-w/2)):min(W, int(cx+w/2))]
        v = None
        if crop.size:
            try:
                v = np.array(DeepFace.represent(img_path=cv2.resize(crop, (224, 224))[:, :, ::-1], model_name="VGG-Face",
                                                detector_backend="skip", enforce_detection=False)[0]["embedding"])
                v = v / np.linalg.norm(v)
            except Exception: v = None
        return _c.setdefault(p, (a, v))
    def cosv(x, y): return float(x @ y) if (x is not None and y is not None) else float("nan")

# ════════════════════════════════════════════════════════════════════════════
#  test — 골든 테스트
# ════════════════════════════════════════════════════════════════════════════
if MODE == "test":
    ok = True
    def chk(name, cond, msg=""):
        global ok; print(f"  {'PASS' if cond else 'FAIL'}  {name}  {msg}", flush=True); ok &= bool(cond)
    S25, P25 = SRC["img00000025"], f"{A1}/simswap/clean/img00000025.png"
    l = irse_loss(S25, P25); a = cosv(fr_embs(S25)[0], fr_embs(P25)[0])
    chk("IR-SE50 loss == paper_cidr_256_perimage simswap/clean/0025 ±1e-4", abs(l - 0.4537721276283264) <= 1e-4, f"{l:.6f}")
    chk("ArcFace cos == 같은 장 ±2e-3 (11-10 은 GPU ORT, CPU/GPU 잡음 실측 최대 1.5e-3)",
        abs(a - 0.526921808719635) <= 2e-3, f"{a:.6f} (차 {abs(a-0.526921808719635):.1e})")
    ids20 = [x.strip() for x in open(f"{E}/runs/eot_ablate/ids_main.txt") if x.strip()]
    A_, V_ = [], []
    for i in ids20:
        c = fr_embs(f"{E}/swaps/celeba/clean/klein9b/{i}.png"); q = fr_embs(f"{E}/runs/confirm20/swaps/klein9b/C_V065_I065/{i}.png")
        A_.append(cosv(c[0], q[0])); V_.append(cosv(c[1], q[1]))
    ma, mv = np.nanmean(A_), np.nanmean(V_)
    chk(f"FR 절차 = swapsim_c20 klein9b C_V065_I065 (ArcF 0.8500 · VGG 0.9007 ±5e-4, 스레드 {T})",
        abs(ma - 0.8500) <= 5e-4 and abs(mv - 0.9007) <= 5e-4, f"ArcF {ma:.4f} VGG {mv:.4f}")
    p = SWAP["simswap"].format(c="clean", i="img00000025"); q = SWAP["simswap"].format(c="FNR", i="img00000025")
    chk("2줄 같은 그림 = (120, 1)", pix_metrics(p, p)[:3] == (120.0, 1.0, False))
    from skimage.metrics import peak_signal_noise_ratio
    chk("2줄 PSNR = skimage ±1e-6", abs(pix_metrics(p, q)[0] - peak_signal_noise_ratio(load01(p), load01(q), data_range=1.0)) <= 1e-6)
    ids20c = [x.strip() for x in open(f"{E}/runs/confirm20/ids_main.txt") if x.strip()]
    Q = [prot_quality(f"{E}/src256/celeba/{i}.png", f"{E}/runs/confirm20/out/main/C_V065_I065/{i}.png") for i in ids20c]   # 1장 런이라 SRC 대신 같은 경로 직접
    ps = 10 * math.log10(1 / np.mean([x["mse"] for x in Q]))
    ss, ll, l2 = (float(np.mean([x[k] for x in Q])) for k in ("ssim", "lpips", "l2"))
    chk("0줄 = quality_confirm20 τ0.65/0.65 (PSNR 45.78·SSIM 0.9858·LPIPS 0.0080·L2 2.2537)",
        len(Q) == 20 and abs(ps - 45.78) < 5e-3 and abs(ss - 0.9858) < 5e-5 and abs(ll - 0.0080) < 5e-5 and abs(l2 - 2.2537) < 5e-5,
        f"PSNR {ps:.3f} SSIM {ss:.5f} LPIPS {ll:.5f} L2 {l2:.5f}")
    for m in MODELS:
        miss = [(c, sum(not os.path.exists(SWAP[m].format(c=c, i=i)) for i in ids)) for c in CONDS]
        miss = [x for x in miss if x[1]]
        chk(f"경로 {m}", not miss, f"결측 {miss}")
    print("ALL PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)

# ════════════════════════════════════════════════════════════════════════════
#  swap / prot — 장별 원값
# ════════════════════════════════════════════════════════════════════════════
OUT = sys.argv[2]; refuse(OUT)
if os.environ.get("SCORE_LIMIT"):                                            # 속도 측정용 — 결과 폴더에 쓰지 말 것
    assert "/results/" not in OUT, "SCORE_LIMIT 산출을 results/ 에 쓰지 않는다"
    ids = ids[:int(os.environ["SCORE_LIMIT"])]
t0 = time.time(); tm = {"irse": 0., "fr": 0., "pix": 0.}
part = open(OUT + ".part", "w", newline=""); w = csv.writer(part)
if MODE == "prot":
    w.writerow(["cond", "id", "psnr", "ssim", "lpips", "l2", "mse", "linf"])
    for g, _ in METH:
        for i in ids:
            if not os.path.exists(PROT(g, i)):                       # 없는 보호본은 행을 쓰지 않는다(보고서가 n 으로 드러낸다)
                print(f"[경고] 보호본 없음 {PROT(g, i)}", flush=True); continue
            q = prot_quality(SRC[i], PROT(g, i))
            w.writerow([g, i] + [f"{q[k]:.8g}" for k in ("psnr", "ssim", "lpips", "l2", "mse", "linf")])
        part.flush(); print(f"[{time.time()-t0:6.0f}s] prot/{g}", flush=True)
else:
    m = sys.argv[3]; assert m in SWAP, m
    w.writerow(["model", "cond", "id", "exists", "irse_loss", "arc_sp", "vgg_sp", "psnr_cc", "ssim_cc", "mse_cc", "resized"])
    for c in CONDS:
        for i in ids:
            p = SWAP[m].format(c=c, i=i)
            if not os.path.exists(p):
                w.writerow([m, c, i, 0] + [""] * 7); continue
            ta = time.time(); se, pe = fr_embs(SRC[i]), fr_embs(p)
            tb = time.time(); il = irse_loss(SRC[i], p); tc = time.time()
            tm["fr"] += tb - ta; tm["irse"] += tc - tb
            row = [m, c, i, 1, f"{il:.8f}", f"{cosv(se[0], pe[0]):.8f}", f"{cosv(se[1], pe[1]):.8f}"]
            pc = SWAP[m].format(c="clean", i=i)
            if c != "clean" and os.path.exists(pc):
                ps, ss, rz, mse = pix_metrics(pc, p); tm["pix"] += time.time() - tc
                row += [f"{ps:.6f}", f"{ss:.8f}", f"{mse:.8g}", int(rz)]
            else:
                row += [""] * 4
            w.writerow(row)
            _c.pop(p, None)                                         # 합성은 한 번만 쓴다(메모리)
        part.flush(); print(f"[{time.time()-t0:6.0f}s] {m}/{c}  누적 FR {tm['fr']:.0f}s · IR-SE50 {tm['irse']:.0f}s · 화소 {tm['pix']:.0f}s", flush=True)
part.close(); os.rename(OUT + ".part", OUT)
print(f"완료 {time.time()-t0:.0f}s -> {OUT}", flush=True)
