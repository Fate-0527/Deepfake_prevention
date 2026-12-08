# -*- coding: utf-8 -*-
"""decoy256_p1 — 디코이 쪽으로 갔는가: cos(디코이, X) 를 IR-SE50(pdbench, 1줄과 같은 코드)·ArcFace(antelopev2 det320, 3줄과 같은 절차)로.
X = 소스, 보호본(칸별), 합성(모델 × 조건). 사용: CUDA_VISIBLE_DEVICES="" python -I score_decoy_sim.py <out.csv>  (있으면 거부)"""
import os, sys, csv, json, numpy as np, torch, cv2
assert os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "CPU 전용"
OUT = sys.argv[1]
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음")
E = "/data2/deepfake/exp256"; R = f"{E}/runs/decoy256_p1"
PDB = "/data2/deepfake/DeepFake_Prevention/Prevention/pdbench"; IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
CKPT = "/data2/deepfake/DeepFake_Prevention/Prevention/REFace/Other_dependencies/arcface/model_ir_se50.pth"
_tl = torch.load; torch.load = lambda *a, **k: _tl(*a, **{**k, "map_location": "cpu"})
sys.path.insert(0, PDB)
from evaluation import evaluate_id as EI
from evaluation.face_idloss import IDLoss
EI.arcface = IDLoss(CKPT).to(EI.DEVICE).eval()
from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05
def arc(p):
    f = app.get(cv2.imread(p))
    if not f: return None
    return max(f, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])).normed_embedding
C = json.load(open(f"{R}/config.json")); DEC = C["decoy"]["local"]
sid = "img00000025"; conds = ["clean"] + [c["tag"] for c in C["cells"]]
MODELS = ["simswap", "blendswap", "uniface", "instantid", "diffswap", "diffface", "qwen2511", "klein9b"]
ed = arc(DEC); td = EI.load_image_as_tensor(DEC)
items = [("source", "-", f"{E}/src256/celeba/{sid}.png")] + [("protected", c, f"{R}/out/main/{c}/{sid}.png") for c in conds[1:]] \
        + [(m, c, f"{R}/swaps/{m}/{c}/{sid}.png") for m in MODELS for c in conds]
w = csv.writer(open(OUT + ".part", "w", newline="")); w.writerow(["what", "cond", "irse_cos_decoy", "arc_cos_decoy"])
for what, c, p in items:
    if not os.path.exists(p): w.writerow([what, c, "", ""]); continue
    ci = 1 - float(EI.compute_id_loss(td, EI.load_image_as_tensor(p)))
    e = arc(p); ca = float(np.dot(ed, e)) if e is not None else float("nan")
    w.writerow([what, c, f"{ci:.6f}", f"{ca:.6f}"]); print(what, c, f"{ci:.3f} {ca:.3f}", flush=True)
del w; os.rename(OUT + ".part", OUT); print("done", OUT)
