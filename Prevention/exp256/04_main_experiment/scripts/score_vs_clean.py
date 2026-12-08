# -*- coding: utf-8 -*-
"""원본 합성 ↔ 보호본 합성 자체를 비교한다 (소스 원본은 쓰지 않는다).
사용: score_vs_clean.py <ids_file> <모델[,모델...]> [--tag 이름]

  SwapSim = cos( FR(원본 합성), FR(보호본 합성) )   낮을수록 둘이 다른 사람
  DCR     = 1 - SwapSim                             (NullSwap 관례의 보조 지표)
  DSR     = SwapSim < 동일인 임계값 인 비율          "원본 합성과 다른 사람으로 판정" 비율
생성이 결정적(시드 고정)이라 원본 합성끼리는 완전히 같다. 따라서 여기서 나오는 차이는
전부 섭동 때문이며, 소스 신원과 무관하게 "합성이 바뀌었다" 를 직접 보여준다.
"""
import os, sys, csv, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, cv2, torch

E = "/data2/deepfake/exp256"; P = "/data2/deepfake/DeepFake_Prevention/Prevention"
IDS, MODELS = sys.argv[1], sys.argv[2].split(",")
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "vsclean"
ids = [l.strip() for l in open(IDS) if l.strip()]
C20 = f"{E}/runs/confirm20/swaps"
CONDS = [("Ours τ0.85/0.75", C20 + "/{m}/C_V085_I075/{i}.png"),
         ("Ours τ0.75/0.70", C20 + "/{m}/C_V075_I070/{i}.png"),
         ("Ours τ0.70/0.65", C20 + "/{m}/C_V070_I065/{i}.png"),
         ("Ours τ0.65/0.65", C20 + "/{m}/C_V065_I065/{i}.png"),
         ("FaceShield e8",  E + "/swaps/celeba/fs8/{m}/{i}.png"),
         ("FaceShield e12", E + "/swaps/celeba/fs12/{m}/{i}.png"),
         ("Initiative",     E + "/swaps/celeba/init/{m}/{i}.png"),
         ("Anti-Forgery",   E + "/swaps/celeba/anti/{m}/{i}.png"),
         ("DF-RAP",         E + "/swaps/celeba/dfrap/{m}/{i}.png")]
CLEAN = E + "/swaps/celeba/clean/{m}/{i}.png"
THR = json.load(open(f"{E}/results/fr_threshold.json"))
OPS = ("EER", "FAR=1%", "FAR=0.1%")

_app = _irse = None
def arc(p):
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis
        _app = FaceAnalysis(name="antelopev2", root=f"{P}/Instant/InstantID-faceswap",
                            providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
        _app.prepare(ctx_id=-1, det_size=(320, 320)); _app.det_model.det_thresh = 0.05
    im = cv2.imread(p); fs = _app.get(im) if im is not None else []
    if not fs: return None
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    return b.embedding / np.linalg.norm(b.embedding)
def irse(p):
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
_c = {}
def emb(e, fn, p):
    k = (e, p)
    if k not in _c: _c[k] = fn(p) if os.path.exists(p) else None
    return _c[k]

rows = []
for enc, fn in (("ArcFace", arc), ("IR-SE50", irse)):
    th = THR[enc]
    print(f"\n=== {enc} ===  동일인 임계값: " + ", ".join(f"{k} {th[k]['th']:.3f}" for k in OPS))
    print(f"{'조건':17s} {'모델':9s} {'n':>3s} {'SwapSim↓':>9s} {'DCR↑':>7s}   DSR↑(%) {'EER':>6s} {'FAR1%':>6s} {'FAR.1%':>6s}")
    for name, pat in CONDS:
        per = []
        for m in MODELS:
            v = []
            for i in ids:
                a = emb(enc, fn, CLEAN.format(m=m, i=i)); pp = pat.format(m=m, i=i)
                if a is None or not os.path.exists(pp): continue
                b = emb(enc, fn, pp)
                v.append(0.0 if b is None else float(a @ b))   # 얼굴 미검출 = 완전히 달라짐
            if not v: continue
            s = float(np.mean(v)); d = {k: float(np.mean([x < th[k]['th'] for x in v])) for k in OPS}
            print(f"{name:17s} {m:9s} {len(v):3d} {s:9.4f} {1-s:7.4f}          " + " ".join(f"{100*d[k]:6.1f}" for k in OPS))
            rows.append([enc, name, m, len(v), f"{s:.4f}", f"{1-s:.4f}"] + [f"{d[k]:.4f}" for k in OPS])
            per.append((s, *[d[k] for k in OPS]))
        if len(per) > 1:
            a = np.array(per)
            print(f"{name:17s} {'평균':9s} {'':>3s} {a[:,0].mean():9.4f} {1-a[:,0].mean():7.4f}          "
                  + " ".join(f"{100*a[:,j].mean():6.1f}" for j in (1, 2, 3)))
            rows.append([enc, name, "AVG", "", f"{a[:,0].mean():.4f}", f"{1-a[:,0].mean():.4f}"]
                        + [f"{a[:,j].mean():.4f}" for j in (1, 2, 3)])
p = f"{E}/results/{TAG}.csv"
with open(p, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["encoder", "cond", "model", "n", "SwapSim", "DCR"] + [f"DSR_{k}" for k in OPS]); w.writerows(rows)
print(f"\n-> {p}")
