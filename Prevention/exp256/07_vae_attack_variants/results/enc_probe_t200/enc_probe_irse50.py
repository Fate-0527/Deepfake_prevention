# -*- coding: utf-8 -*-
"""IR-SE50(REFace model_ir_se50.pth, md5 ccee24aa = CIDR 채점기) 를 인코더 탐침에 추가. 채점기(score_irs.py irse_loss)와 같은 경로:
pdbench evaluate_id.load_image_as_tensor → compute_id_loss(=1−cos). cos = 1 − loss."""
import sys, csv, time, torch
E = "/data2/deepfake/exp256"; P = "/data2/deepfake/DeepFake_Prevention/Prevention"
_tl = torch.load; torch.load = lambda *a, **k: _tl(*a, **{**k, "map_location": "cpu"})
sys.path.insert(0, f"{P}/pdbench")
from evaluation import evaluate_id as EI
from evaluation.face_idloss import IDLoss
assert str(EI.DEVICE) == "cpu", EI.DEVICE
EI.arcface = IDLoss(f"{P}/REFace/Other_dependencies/arcface/model_ir_se50.pth").to(EI.DEVICE).eval()
torch.load = _tl
torch.set_num_threads(8)
M = ["dfrap", "fs8", "fs12", "init", "anti", "cmua", "o800e8"]
ids = [r["pair_id"] for r in csv.DictReader(open(f"{E}/csv/clean_celeba_test200.csv"))]
out = []; t0 = time.time()
import os
for n, i in enumerate(ids):
    s = EI.load_image_as_tensor(f"{E}/src256/celeba/{i}.png")
    for m in M:
        p = f"{E}/prot/celeba/{m}/{i}.png"
        if os.path.exists(p):
            out.append({"id": i, "method": m, "irse50": 1.0 - EI.compute_id_loss(s, EI.load_image_as_tensor(p))})
    if n % 50 == 0: print(n, f"{time.time()-t0:.0f}s", flush=True)
w = csv.DictWriter(open(sys.argv[1], "w", newline=""), fieldnames=["id", "method", "irse50"]); w.writeheader(); w.writerows(out)
print("wrote", len(out))
