# -*- coding: utf-8 -*-
"""메인 실험 채점.  사용: score_main.py <config.json> [--fid] [--models m1,m2]

score_all.py 와 같은 지표 정의를 쓰되(SSIM·LPIPS-alex·PSNR=평균 MSE 기준), 다음을 더한다.
  - 평가 인코더 2종: ArcFace(antelopev2) + IR-SE50(고정 크롭) — ID 항 누수 교차검증
  - PSR(보호 성공률) 3개 운용점 + 보호 전(clean) PSR — results/fr_threshold.json
  - G. 원격 스왑 재현성: 이번 세션 clean 스왑 vs 기존 clean 스왑
표본은 config 의 ids_file(홀드아웃 150장)로 한정. 비교군은 기존 200장 자산에서 같은 150장만 본다.
CIDR 분모는 모든 조건이 같은 기존 clean 스왑(swaps/celeba/clean)을 쓴다.

산출: results/<name>_{A,C,G,E}.csv, results/<name>_summary.md
"""
import os, sys, csv, json, math, warnings
os.environ["CUDA_VISIBLE_DEVICES"] = ""             # CPU 전용 — 실행 중인 GPU 작업과 겹치지 않게
warnings.filterwarnings("ignore")
import numpy as np, cv2
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

E = "/data2/deepfake/exp256"
P = "/data2/deepfake/DeepFake_Prevention/Prevention"
IR = f"{P}/Instant/InstantID-faceswap"
IRSE = f"{P}/REFace/Other_dependencies/arcface/model_ir_se50.pth"
C = json.load(open(sys.argv[1]))
NAME = C["name"]
USE_FID = "--fid" in sys.argv
MODELS = C.get("swap_models", ["klein9b", "klein4b", "qwen2511", "qwen2509"])
for a in sys.argv:
    if a.startswith("--models"): MODELS = sys.argv[sys.argv.index(a) + 1].split(",")
OURS = C["cells"][0]["tag"]
BASE = C.get("baselines", ["fs8", "fs12", "init", "anti", "dfrap"])
CONDS = [OURS] + BASE
LABEL = {OURS: f"Ours τ{C['cells'][0]['tau_vae']}/{C['cells'][0]['tau_id']}", "fs8": "FaceShield e8",
         "fs12": "FaceShield e12", "init": "Initiative", "anti": "Anti-Forgery", "dfrap": "DF-RAP"}
ids = [l.strip() for l in open(C["ids_file"]) if l.strip()]
RUN = os.path.dirname(C["out_root"])

src_path = lambda i: f"{E}/src256/celeba/{i}.png"
def prot_path(c, i):
    return f"{C['out_root']}/main/{c}/{i}.png" if c == OURS else f"{E}/prot/celeba/{c}/{i}.png"
def swap_path(c, m, i):
    if c == OURS:          return f"{RUN}/swaps/{m}/{c}/{i}.png"
    if c == "clean_new":   return f"{RUN}/swaps/{m}/clean/{i}.png"
    return f"{E}/swaps/celeba/{c}/{m}/{i}.png"          # clean 포함 기존 자산

THR = json.load(open(f"{E}/results/fr_threshold.json"))
OPS = ("EER", "FAR=1%", "FAR=0.1%")
os.makedirs(f"{E}/results", exist_ok=True)
MD = []
def out(line=""):
    print(line, flush=True); MD.append(line)
def write_csv(tag, header, rows):
    p = f"{E}/results/{NAME}_{tag}.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(f"  -> {p}", flush=True)

# ── 도구 (score_all.py 와 같은 정의) ───────────────────────────────────────
def load01(p): return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.
_lp = None
def lpips_fn(a, b):
    global _lp
    import torch
    if _lp is None:
        import lpips; torch.set_num_threads(10)
        _lp = lpips.LPIPS(net="alex", verbose=False).eval()
    with torch.no_grad():
        t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1
        return float(_lp(t(a), t(b)).item())
_inc = None
def inception_feat(a):
    global _inc
    import torch
    if _inc is None:
        from pytorch_fid.inception import InceptionV3
        _inc = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval()
    with torch.no_grad():
        return _inc(torch.from_numpy(a).permute(2, 0, 1)[None])[0].squeeze(-1).squeeze(-1)[0].numpy()
def frechet(m1, s1, m2, s2, eps=1e-6):
    from scipy import linalg
    d = m1 - m2; cm, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(cm).all():
        off = np.eye(s1.shape[0]) * eps; cm = linalg.sqrtm((s1 + off).dot(s2 + off))
    return float(d.dot(d) + np.trace(s1) + np.trace(s2) - 2 * np.trace(np.real(cm)))

# ── 평가 인코더 (score_cidr_cells.py 와 같은 전처리) ────────────────────────
_app, _net, _cache = None, None, {}
def emb(enc, p):
    key = (enc, p)
    if key in _cache: return _cache[key]
    global _app, _net
    e = None
    if os.path.exists(p):
        if enc == "ArcFace":
            if _app is None:
                from insightface.app import FaceAnalysis
                _app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                                    allowed_modules=["detection", "recognition"])
                _app.prepare(ctx_id=-1, det_size=(320, 320)); _app.det_model.det_thresh = 0.05
            im = cv2.imread(p); fs = _app.get(im) if im is not None else None
            if fs:
                b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
                e = b.embedding / np.linalg.norm(b.embedding)
        else:
            import torch
            if _net is None:
                sys.path.insert(0, f"{P}/REFace")
                from src.Face_models.encoders.model_irse import Backbone
                _net = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode="ir_se")
                _net.load_state_dict(torch.load(IRSE, map_location="cpu")); _net.eval()
            im = cv2.imread(p)
            if im is not None:
                im = cv2.resize(im, (256, 256))[:, :, ::-1][35:223, 32:220]
                im = cv2.resize(im, (112, 112)).astype(np.float32) / 255.
                t = torch.from_numpy(im.transpose(2, 0, 1).copy())[None]
                with torch.no_grad():
                    v = _net((t - 0.5) / 0.5)[0][0].numpy()
                e = v / np.linalg.norm(v)
    _cache[key] = e
    return e

def isms(enc, cond, m):
    """{sid: cos(원본 소스, 스왑)} — 검출 실패 이미지는 빠진다"""
    r = {}
    for i in ids:
        a, b = emb(enc, src_path(i)), emb(enc, swap_path(cond, m, i))
        if a is not None and b is not None: r[i] = float(a @ b)
    return r
psr = lambda v, enc: {k: float(np.mean([x < THR[enc][k]["th"] for x in v])) for k in OPS}
fmt_psr = lambda d: " ".join(f"{100*d[k]:6.1f}" for k in OPS)

out(f"# {NAME} 채점 — 홀드아웃 {len(ids)}장, 모델 {MODELS}")
out()

# ── A. 보호본 화질 ─────────────────────────────────────────────────────────
out("## A. 보호본 화질 (원본 소스 ↔ 보호본)")
out("```")
hdr = f"{'조건':18s} {'n':>4s} {'L∞':>6s} {'평균|d|':>7s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s}" + (f" {'FID':>7s}" if USE_FID else "")
out(hdr)
rowsA = []
sf = None
if USE_FID:
    f = np.stack([inception_feat(load01(src_path(i))) for i in ids], 0); sf = (f.mean(0), np.cov(f, rowvar=False))
for c in CONDS:
    L, M, MSE, S, LP, F = [], [], [], [], [], []
    for i in ids:
        p = prot_path(c, i)
        if not os.path.exists(p): continue
        a, b = load01(src_path(i)), load01(p); d = np.abs(a - b) * 255
        L.append(d.max()); M.append(d.mean()); MSE.append(float(((a - b) ** 2).mean()))
        S.append(float(ssim_fn(a, b, channel_axis=2, data_range=1.0))); LP.append(lpips_fn(a, b))
        if USE_FID: F.append(inception_feat(b))
    if not MSE: out(f"{LABEL[c]:18s} 자산 없음"); continue
    psnr = 10 * math.log10(1 / max(np.mean(MSE), 1e-12))
    line = f"{LABEL[c]:18s} {len(MSE):4d} {np.mean(L):6.1f} {np.mean(M):7.2f} {psnr:7.2f} {np.mean(S):7.4f} {np.mean(LP):7.4f}"
    row = [c, len(MSE), f"{np.mean(L):.2f}", f"{np.mean(M):.3f}", f"{psnr:.2f}", f"{np.mean(S):.4f}", f"{np.mean(LP):.4f}"]
    if USE_FID:
        ff = np.stack(F, 0); fid = frechet(sf[0], sf[1], ff.mean(0), np.cov(ff, rowvar=False))
        line += f" {fid:7.2f}"; row.append(f"{fid:.2f}")
    out(line); rowsA.append(row)
out("```")
js = [json.load(open(p)) for p in (f"{C['out_root']}/main/{OURS}/{i}.json" for i in ids) if os.path.exists(p)]
if js:
    nv = sum(1 for j in js if j["viol"] > 1e-6)
    out(f"Ours 제약 달성: {len(js)-nv}/{len(js)}장 viol=0, L∞ 중앙 {np.median([j['Linf'] for j in js]):.0f} "
        f"(최대 {max(j['Linf'] for j in js):.0f}), L2 평균 {np.mean([j['L2'] for j in js]):.3f}")
write_csv("A", ["cond", "n", "Linf", "mean_abs_delta", "PSNR", "SSIM", "LPIPS"] + (["FID"] if USE_FID else []), rowsA)
out()

# ── C. 방어 성능 ───────────────────────────────────────────────────────────
rowsC = []
for enc in ("ArcFace", "IR-SE50"):
    out(f"## C. 방어 성능 — {enc}")
    out("PSR 임계값: " + ", ".join(f"{k} {THR[enc][k]['th']:.3f}" for k in OPS))
    out("```")
    out(f"{'조건':18s} {'모델':9s} {'n':>4s} {'ISM↓':>7s} {'CIDR↑':>7s}   PSR↑(%) {'EER':>6s} {'FAR1%':>6s} {'FAR.1%':>6s}")
    cl = {m: isms(enc, "clean", m) for m in MODELS}
    for m in MODELS:
        v = list(cl[m].values())
        if not v: continue
        p = psr(v, enc)
        out(f"{'(clean)':18s} {m:9s} {len(v):4d} {np.mean(v):7.4f} {'-':>7s}           {fmt_psr(p)}")
        rowsC.append([enc, "clean", m, len(v), f"{np.mean(v):.4f}", "", *[f"{p[k]:.4f}" for k in OPS]])
    for c in CONDS:
        per = []
        for m in MODELS:
            if not cl[m]: continue
            v = list(isms(enc, c, m).values())
            if not v: continue
            ism_c, ip = float(np.mean(list(cl[m].values()))), float(np.mean(v))
            cidr = max(0.0, 1 - (1 - ism_c) / (1 - ip)) if ip < 1 else 0.0
            p = psr(v, enc); per.append((ip, cidr, *[p[k] for k in OPS]))
            out(f"{LABEL[c]:18s} {m:9s} {len(v):4d} {ip:7.4f} {cidr:7.4f}           {fmt_psr(p)}")
            rowsC.append([enc, c, m, len(v), f"{ip:.4f}", f"{cidr:.4f}", *[f"{p[k]:.4f}" for k in OPS]])
        if per:
            a = np.array(per)
            out(f"{LABEL[c]:18s} {'평균':9s} {'':>4s} {a[:,0].mean():7.4f} {a[:,1].mean():7.4f}           "
                + " ".join(f"{100*a[:,j].mean():6.1f}" for j in (2, 3, 4)))
            rowsC.append([enc, c, "AVG", "", f"{a[:,0].mean():.4f}", f"{a[:,1].mean():.4f}",
                          *[f"{a[:,j].mean():.4f}" for j in (2, 3, 4)]])
    out("```")
    out()
write_csv("C", ["encoder", "cond", "model", "n", "ISM", "CIDR"] + [f"PSR_{k}" for k in OPS], rowsC)

# ── G. 원격 스왑 재현성 ────────────────────────────────────────────────────
out("## G. 원격 스왑 재현성 (이번 세션 clean ↔ 기존 clean, ArcFace)")
out("```")
rowsG = []
for m in MODELS:
    old, new = isms("ArcFace", "clean", m), isms("ArcFace", "clean_new", m)
    k = sorted(set(old) & set(new))
    if len(k) < 3: out(f"{m:9s} 비교 불가 (공통 {len(k)}장)"); continue
    a, b = np.array([old[i] for i in k]), np.array([new[i] for i in k])
    d, r = float(np.mean(np.abs(a - b))), float(np.corrcoef(a, b)[0, 1])
    flag = "" if (d <= 0.03 and r >= 0.9) else "  <- 재현성 의심: 비교군 스왑과 같은 조건이라 보기 어렵다"
    out(f"{m:9s} n={len(k):3d} 기존 {a.mean():.4f} / 이번 {b.mean():.4f}  평균|Δ| {d:.4f}  r {r:.3f}{flag}")
    rowsG.append([m, len(k), f"{a.mean():.4f}", f"{b.mean():.4f}", f"{d:.4f}", f"{r:.4f}"])
out("```")
write_csv("G", ["model", "n", "clean_old", "clean_new", "mean_abs_diff", "pearson_r"], rowsG)
out()

# ── E. 보호본 생성 시간 ────────────────────────────────────────────────────
prov = f"{C['out_root']}/main/provenance.tsv"
if os.path.exists(prov):
    rr = [r for r in csv.DictReader(open(prov), delimiter="\t") if r["result"] == "ok"]
    out("## E. Ours 보호본 생성 시간")
    out("```")
    rowsE = []
    for w in sorted({r["worker"] for r in rr}):
        s = [float(r["sec"]) for r in rr if r["worker"] == w]
        dev = "Blackwell RTX PRO 6000" if w == "bw" else "로컬 RTX A6000"
        out(f"{w:6s} {dev:22s} {len(s):4d}장  장당 {np.mean(s):7.0f}s  (중앙 {np.median(s):.0f}s)")
        rowsE.append([w, dev, len(s), f"{np.mean(s):.1f}", f"{np.median(s):.1f}"])
    out("```")
    out("장당 시간은 자원이 다르면 직접 비교할 수 없다 — 장비를 같이 읽을 것.")
    write_csv("E", ["worker", "device", "n", "sec_mean", "sec_median"], rowsE)

open(f"{E}/results/{NAME}_summary.md", "w").write("\n".join(MD) + "\n")
print(f"\n-> {E}/results/{NAME}_summary.md")
