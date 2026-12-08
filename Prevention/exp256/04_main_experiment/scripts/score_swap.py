# -*- coding: utf-8 -*-
"""보호본 합성(스왑) 평가.  사용: score_swap.py <ids_file> <모델[,모델...]> [--tag 이름] [--no-facenet]

세 가지를 낸다.
  [1] 원본 합성 ↔ 보호본 합성   화소 수준 교란량: L2(=√MSE), PSNR, SSIM, LPIPS
      방어가 합성 결과를 얼마나 바꿨는가. 논문 표 3 의 L2↑ · PSNR↓ 에 해당.
  [2] 소스 원본 ↔ 보호본 합성   신원 유사도 ISM↓ 과 CIDR↑ (인코더 3종)
      소스 신원이 합성 결과로 얼마나 전이됐는가. 논문 표 3 의 ISM↓ · CIDR↑, 표 2 에 해당.
  [3] 보호본 합성의 신원 인식 결과
      PSR = 합성이 소스 인물로 "인식되지 않는" 비율 (운용점 3개). 얼굴 검출 실패율도 함께.

인코더
  ArcFace  antelopev2(glintr100)  — 공격의 ID 항(w600k_r50)과 같은 계열. 누수 가능성 있음
  IR-SE50  고정 크롭             — 논문 CIDR 규약
  FaceNet  InceptionResnetV1(VGGFace2) + MTCNN — 구조·학습셋 모두 다른 외부 인식기
CIDR 분모(clean ISM)는 조건마다 같은 기존 clean 스왑에서 구한다.
"""
import os, sys, csv, json, math, warnings
warnings.filterwarnings("ignore")
import numpy as np, cv2
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

E = "/data2/deepfake/exp256"
P = "/data2/deepfake/DeepFake_Prevention/Prevention"
IDS, MODELS = sys.argv[1], sys.argv[2].split(",")
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "swap"
USE_FN = "--no-facenet" not in sys.argv
ids = [l.strip() for l in open(IDS) if l.strip()]
C20 = f"{E}/runs/confirm20/swaps"

# 조건: (표시이름, 스왑 경로 패턴)   {m}=모델, {i}=이미지
CONDS = [
    ("Ours τ0.85/0.75", C20 + "/{m}/C_V085_I075/{i}.png"),
    ("Ours τ0.75/0.70", C20 + "/{m}/C_V075_I070/{i}.png"),
    ("Ours τ0.70/0.65", C20 + "/{m}/C_V070_I065/{i}.png"),
    ("Ours τ0.65/0.65", C20 + "/{m}/C_V065_I065/{i}.png"),
    ("FaceShield e8",   E + "/swaps/celeba/fs8/{m}/{i}.png"),
    ("FaceShield e12",  E + "/swaps/celeba/fs12/{m}/{i}.png"),
    ("Initiative",      E + "/swaps/celeba/init/{m}/{i}.png"),
    ("Anti-Forgery",    E + "/swaps/celeba/anti/{m}/{i}.png"),
    ("DF-RAP",          E + "/swaps/celeba/dfrap/{m}/{i}.png"),
]
CLEAN = E + "/swaps/celeba/clean/{m}/{i}.png"
SRC = E + "/src256/celeba/{i}.png"

THR = json.load(open(f"{E}/results/fr_threshold.json"))
OPS = ("EER", "FAR=1%", "FAR=0.1%")
load = lambda p: np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.

_lp = None
def lpips_fn(a, b):
    global _lp
    import torch
    if _lp is None:
        import lpips; torch.set_num_threads(8)
        _lp = lpips.LPIPS(net="alex", verbose=False).eval()
    with torch.no_grad():
        t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1
        return float(_lp(t(a), t(b)).item())

# ── 인코더 ────────────────────────────────────────────────────────────────
import torch
_app = _irse = _fn = None
def _arc(p):
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis
        _app = FaceAnalysis(name="antelopev2", root=f"{P}/Instant/InstantID-faceswap",
                            providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
        _app.prepare(ctx_id=-1, det_size=(320, 320)); _app.det_model.det_thresh = 0.05
    im = cv2.imread(p)
    fs = _app.get(im) if im is not None else []
    if not fs: return None
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    return b.embedding / np.linalg.norm(b.embedding)
def _irse_e(p):
    global _irse
    if _irse is None:
        sys.path.insert(0, f"{P}/REFace")
        from src.Face_models.encoders.model_irse import Backbone
        _irse = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode="ir_se")
        _irse.load_state_dict(torch.load(f"{P}/REFace/Other_dependencies/arcface/model_ir_se50.pth", map_location="cpu"))
        _irse.eval()
    im = cv2.imread(p)
    if im is None: return None
    x = cv2.resize(im, (256, 256))[:, :, ::-1][35:223, 32:220]
    x = cv2.resize(x, (112, 112)).astype(np.float32) / 255.
    with torch.no_grad():
        v = _irse((torch.from_numpy(x.transpose(2, 0, 1).copy())[None] - 0.5) / 0.5)[0][0].numpy()
    return v / np.linalg.norm(v)
def _facenet(p):
    global _fn
    if _fn is None:
        from facenet_pytorch import MTCNN, InceptionResnetV1
        d = "cuda" if torch.cuda.is_available() else "cpu"
        _fn = (MTCNN(image_size=160, margin=0, device=d, selection_method="largest"),
               InceptionResnetV1(pretrained="vggface2").eval().to(d), d)
    mt, net, d = _fn
    im = cv2.imread(p)
    if im is None: return None
    with torch.no_grad():
        f = mt(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        if f is None: return None
        v = net(f.unsqueeze(0).to(d))[0]
    return (v / v.norm()).cpu().numpy()

ENCS = [("ArcFace", _arc), ("IR-SE50", _irse_e)] + ([("FaceNet", _facenet)] if USE_FN else [])
_cache = {}
def emb(enc, fn, p):
    k = (enc, p)
    if k not in _cache: _cache[k] = fn(p) if os.path.exists(p) else None
    return _cache[k]

MD = []
def out(s=""):
    print(s, flush=True); MD.append(s)
def wcsv(tag, hdr, rows):
    p = f"{E}/results/{TAG}_{tag}.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print(f"  -> {p}", flush=True)

out(f"# 보호본 합성 평가 — 이미지 {len(ids)}장, 모델 {MODELS}\n")

# ── [1] 원본 합성 ↔ 보호본 합성 ────────────────────────────────────────────
out("## [1] 원본 합성 ↔ 보호본 합성 (화소 수준 교란량)")
out("L2·LPIPS 는 클수록, PSNR·SSIM 은 작을수록 합성이 많이 바뀐 것이다.")
out("```")
out(f"{'조건':17s} {'모델':9s} {'n':>3s} {'L2↑':>7s} {'PSNR↓':>7s} {'SSIM↓':>7s} {'LPIPS↑':>7s}")
rows1 = []
for name, pat in CONDS:
    per = []
    for m in MODELS:
        L2, PS, SS, LP = [], [], [], []
        for i in ids:
            pc, pp = CLEAN.format(m=m, i=i), pat.format(m=m, i=i)
            if not (os.path.exists(pc) and os.path.exists(pp)): continue
            a, b = load(pc), load(pp)
            if a.shape != b.shape:
                b = np.asarray(Image.open(pp).convert("RGB").resize((a.shape[1], a.shape[0])), np.float32) / 255.
            mse = float(((a - b) ** 2).mean())
            L2.append(math.sqrt(mse)); PS.append(10 * math.log10(1 / max(mse, 1e-12)))
            SS.append(float(ssim_fn(a, b, channel_axis=2, data_range=1.0))); LP.append(lpips_fn(a, b))
        if not L2: continue
        v = (np.mean(L2), np.mean(PS), np.mean(SS), np.mean(LP)); per.append(v)
        out(f"{name:17s} {m:9s} {len(L2):3d} {v[0]:7.4f} {v[1]:7.2f} {v[2]:7.4f} {v[3]:7.4f}")
        rows1.append([name, m, len(L2), f"{v[0]:.4f}", f"{v[1]:.2f}", f"{v[2]:.4f}", f"{v[3]:.4f}"])
    if len(per) > 1:
        a = np.array(per)
        out(f"{name:17s} {'평균':9s} {'':>3s} {a[:,0].mean():7.4f} {a[:,1].mean():7.2f} {a[:,2].mean():7.4f} {a[:,3].mean():7.4f}")
        rows1.append([name, "AVG", "", f"{a[:,0].mean():.4f}", f"{a[:,1].mean():.2f}", f"{a[:,2].mean():.4f}", f"{a[:,3].mean():.4f}"])
out("```"); out()
wcsv("disrupt", ["cond", "model", "n", "L2", "PSNR", "SSIM", "LPIPS"], rows1)

# ── [2][3] 소스 ↔ 보호본 합성 + 인식 결과 ──────────────────────────────────
rows2, rows3 = [], []
for enc, fn in ENCS:
    has_th = enc in THR
    out(f"## [2][3] 소스 ↔ 보호본 합성 — {enc}")
    if has_th:
        out("PSR 임계값: " + ", ".join(f"{k} {THR[enc][k]['th']:.3f}" for k in OPS))
    else:
        out("(이 인코더의 임계값이 없어 PSR 은 생략한다)")
    out("```")
    h = f"{'조건':17s} {'모델':9s} {'n':>3s} {'ISM↓':>7s} {'CIDR↑':>7s}"
    if has_th: h += f"   PSR↑(%) {'EER':>6s} {'FAR1%':>6s} {'FAR.1%':>6s}  {'미검출':>5s}"
    out(h)
    cl = {}
    for m in MODELS:
        v = {}
        for i in ids:
            a, b = emb(enc, fn, SRC.format(i=i)), emb(enc, fn, CLEAN.format(m=m, i=i))
            if a is not None and b is not None: v[i] = float(a @ b)
        cl[m] = v
        if v:
            ic0 = float(np.mean(list(v.values())))
            line = f"{'(clean)':17s} {m:9s} {len(v):3d} {ic0:7.4f} {'-':>7s}"
            r0 = [enc, "(clean)", m, len(v), f"{ic0:.4f}", ""]
            if has_th:
                p = {k: float(np.mean([x < THR[enc][k]['th'] for x in v.values()])) for k in OPS}
                line += "           " + " ".join(f"{100*p[k]:6.1f}" for k in OPS) + f"  {100*(1-len(v)/len(ids)):5.1f}"
                r0 += [f"{p[k]:.4f}" for k in OPS] + [f"{100*(1-len(v)/len(ids)):.1f}"]
            out(line); rows2.append(r0)
    for name, pat in CONDS:
        per = []
        for m in MODELS:
            if not cl[m]: continue
            v, nd = [], 0
            for i in ids:
                a = emb(enc, fn, SRC.format(i=i)); pp = pat.format(m=m, i=i)
                if a is None or not os.path.exists(pp): continue
                b = emb(enc, fn, pp)
                if b is None: nd += 1; continue        # 합성에서 얼굴 미검출
                v.append(float(a @ b))
            if not v: continue
            ic, ip = float(np.mean(list(cl[m].values()))), float(np.mean(v))
            cidr = max(0.0, 1 - (1 - ic) / (1 - ip)) if ip < 1 else 0.0
            line = f"{name:17s} {m:9s} {len(v):3d} {ip:7.4f} {cidr:7.4f}"
            r2 = [enc, name, m, len(v), f"{ip:.4f}", f"{cidr:.4f}"]
            if has_th:
                p = {k: float(np.mean([x < THR[enc][k]['th'] for x in v])) for k in OPS}
                ndr = 100 * nd / max(len(v) + nd, 1)
                line += "           " + " ".join(f"{100*p[k]:6.1f}" for k in OPS) + f"  {ndr:5.1f}"
                r2 += [f"{p[k]:.4f}" for k in OPS] + [f"{ndr:.1f}"]
                per.append((ip, cidr, *[p[k] for k in OPS]))
            else:
                per.append((ip, cidr))
            out(line); rows2.append(r2)
        if len(per) > 1:
            a = np.array(per)
            line = f"{name:17s} {'평균':9s} {'':>3s} {a[:,0].mean():7.4f} {a[:,1].mean():7.4f}"
            r2 = [enc, name, "AVG", "", f"{a[:,0].mean():.4f}", f"{a[:,1].mean():.4f}"]
            if has_th:
                line += "           " + " ".join(f"{100*a[:,j].mean():6.1f}" for j in (2, 3, 4)) + "       "
                r2 += [f"{a[:,j].mean():.4f}" for j in (2, 3, 4)] + [""]
            out(line); rows2.append(r2)
    out("```"); out()
hdr2 = ["encoder", "cond", "model", "n", "ISM", "CIDR"] + [f"PSR_{k}" for k in OPS] + ["nodetect_pct"]
wcsv("identity", hdr2, [r + [""] * (len(hdr2) - len(r)) for r in rows2])
open(f"{E}/results/{TAG}_summary.md", "w").write("\n".join(MD) + "\n")
print(f"\n-> {E}/results/{TAG}_summary.md")
