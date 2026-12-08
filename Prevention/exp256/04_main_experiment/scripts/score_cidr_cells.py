# -*- coding: utf-8 -*-
"""칸별 방어 성능.  사용: score_cidr_cells.py <config.json> <pilot|main> [모델]

  ISM  = cos(FR(원본 소스), FR(보호본 스왑))      — 낮을수록 방어 성공
  CIDR = max(0, 1 - (1-ISM_clean)/(1-ISM_prot))

평가 인코더를 둘로 잰다. 공격의 ID 항이 ArcFace(r50)를 직접 공격하므로
같은 계열인 ArcFace 평가는 ID 주도 조건을 부풀린다(과거 24~29%). 논문 CIDR
이 쓰는 IR-SE50 은 아키텍처가 달라 그 편향이 작다. 둘이 어긋나면 그 칸의
우위는 평가 인코더 덕일 수 있다.
"""
import os, sys, json, warnings
import numpy as np, cv2
warnings.filterwarnings("ignore")

E = "/data2/deepfake/exp256"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
IRSE = "/data2/deepfake/DeepFake_Prevention/Prevention/REFace/Other_dependencies/arcface/model_ir_se50.pth"

cfg_path, mode = sys.argv[1], sys.argv[2]
MODEL = sys.argv[3] if len(sys.argv) > 3 else "klein9b"
C = json.load(open(cfg_path))
SWAP = f"{os.path.dirname(C['out_root'])}/swaps/{MODEL}"
ids = [l.strip() for l in open(C["pilot"]["ids_file"] if mode == "pilot" else C["ids_file"]) if l.strip()]
tags = [c["tag"] for c in C["cells"]]
if mode == "pilot":
    tags = [t for t in tags if t in set(C["pilot"]["cells"])]

# ── 인코더 1: ArcFace (InsightFace antelopev2) ─────────────────────────────
from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320))
app.det_model.det_thresh = 0.05

def emb_arc(p):
    if not os.path.exists(p): return None
    im = cv2.imread(p)
    fs = app.get(im) if im is not None else None
    if not fs: return None
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    return b.embedding / np.linalg.norm(b.embedding)

# ── 인코더 2: IR-SE50 (논문 CIDR 과 같은 고정 크롭) ─────────────────────────
import torch
emb_irse = None
try:
    import sys as _s
    _s.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/REFace")
    from src.Face_models.encoders.model_irse import Backbone
    net = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode="ir_se")
    net.load_state_dict(torch.load(IRSE, map_location="cpu"))
    net.eval().cuda()

    def emb_irse(p):
        if not os.path.exists(p): return None
        im = cv2.imread(p)
        if im is None: return None
        im = cv2.resize(im, (256, 256))[:, :, ::-1]
        im = im[35:223, 32:220]                        # 논문 CIDR 과 같은 고정 크롭
        im = cv2.resize(im, (112, 112)).astype(np.float32) / 255.
        t = torch.from_numpy(im.transpose(2, 0, 1).copy())[None].cuda()
        with torch.no_grad():
            v = net((t - 0.5) / 0.5)[0][0].cpu().numpy()   # Backbone 은 [텐서(1,512)] 를 돌려준다
        return v / np.linalg.norm(v)
except Exception as ex:
    emb_irse = None
    print(f"[warn] IR-SE50 미탑재 — ArcFace 만 보고합니다 ({type(ex).__name__}: {ex})")

ENCS = [("ArcFace", emb_arc)] + ([("IR-SE50", emb_irse)] if emb_irse else [])

# 보호 성공률 PSR = P[cos(소스, 스왑) < th]. th 는 calc_fr_threshold.py 가 CelebA-HQ 신원
# (우리 200장 제외, src256 과 같은 전처리)에서 구한 운용점. 임계값이 높을수록 방어에 유리하므로
# 운용점 셋을 모두 보고하고, 보호 전(clean) 값과 나란히 본다.
THF = f"{E}/results/fr_threshold.json"
THR = json.load(open(THF)) if os.path.exists(THF) else {}
OPS = ("EER", "FAR=1%", "FAR=0.1%")
def psr(vals, ename):
    if ename not in THR: return None
    return {k: float(np.mean([x < THR[ename][k]["th"] for x in vals])) for k in OPS}
def psr_str(d):
    return "  ".join(f"{100*d[k]:5.1f}%" for k in OPS) if d else ""
out = {}
for ename, emb in ENCS:
    src = {i: emb(f"{E}/src256/celeba/{i}.png") for i in ids}
    cl = [float(e @ src[i]) for i in ids
          if src.get(i) is not None and (e := emb(f"{SWAP}/clean/{i}.png")) is not None]
    if not cl:
        print(f"[{ename}] clean 스왑 없음 — 건너뜀"); continue
    ism_clean = float(np.mean(cl))
    pc = psr(cl, ename)
    print(f"\n[{ename}] clean ISM {ism_clean:.4f}  (n={len(cl)})")
    if pc:
        print("  PSR 임계값  " + "  ".join(f"{k} {THR[ename][k]['th']:.3f}" for k in OPS))
    print(f"{'칸':14s} {'n':>2s} {'ISM↓':>7s} {'CIDR↑':>7s}" +
          ("   PSR↑ " + " ".join(f"{k:>7s}" for k in OPS) if pc else ""))
    if pc:
        print(f"{'(clean)':14s} {len(cl):2d} {ism_clean:7.4f} {'-':>7s}         {psr_str(pc)}")
    out[ename] = {"clean": ism_clean, "cells": {}}
    if pc:
        out[ename]["psr_clean"] = pc
        out[ename]["thresholds"] = {k: THR[ename][k]["th"] for k in OPS}
    for t in tags:
        v = [float(e @ src[i]) for i in ids
             if src.get(i) is not None and (e := emb(f"{SWAP}/{t}/{i}.png")) is not None]
        if not v:
            print(f"{t:14s}  자산 없음"); continue
        ip = float(np.mean(v))
        cidr = max(0.0, 1 - (1 - ism_clean) / (1 - ip)) if ip < 1 else 0.0
        out[ename]["cells"][t] = {"n": len(v), "ism": ip, "cidr": cidr}
        pv = psr(v, ename)
        if pv:
            out[ename]["cells"][t]["psr"] = pv
        print(f"{t:14s} {len(v):2d} {ip:7.4f} {cidr:7.3f}" + (f"         {psr_str(pv)}" if pv else ""))

dst = f"{SWAP}/cidr_{mode}.json"
json.dump(out, open(dst, "w"), ensure_ascii=False, indent=1)
print(f"\n-> {dst}")
if len(ids) < 10:
    print(f"\n[주의] 이미지 {len(ids)}장 — 선별용입니다. 칸 사이 순위는 "
          f"이 수치로 확정하지 말고 후보를 20장으로 재생성해 다시 재십시오.")
