# -*- coding: utf-8 -*-
"""스텝을 늘리면 공격이 '자기 전처리 격자'에 과적합하는가.

공격은 자기가 저장해 둔 kps/theta 로 정렬해 s_id 를 잰다. 실제 스왑 파이프라인은
자기 검출기로 다시 정렬하므로 격자가 다르다. 그 차이에서 무너지면 CIDR 로 안 옮겨간다.

여기서는 공격 경로를 전혀 쓰지 않고, 독립적인 insightface 검출+정렬로
  cos( emb(원본), emb(보호본) )
를 다시 잰다. 낮을수록 신원 교란이 '전처리를 바꿔도' 살아남는다는 뜻이다.
추가로 리사이즈 왕복(0.5배)·JPEG(q=90) 을 거친 보호본으로도 같은 값을 잰다.
"""
import os, sys, json, glob, io
import numpy as np
import cv2
from PIL import Image
from insightface.app import FaceAnalysis

E = "/data2/deepfake/exp256"
SRC = f"{E}/pilot/src256"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
TAGS = sys.argv[1:] or ["T0", "V3", "G1", "G3"]

app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320))
app.det_model.det_thresh = 0.05

def emb(bgr):
    fs = app.get(bgr)
    if not fs:
        return None
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    v = b.embedding
    return v / np.linalg.norm(v)

def variants(p):
    im = Image.open(p).convert("RGB")
    yield "원본", cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    h = im.resize((128, 128), Image.BILINEAR).resize((256, 256), Image.BILINEAR)
    yield "리사이즈", cv2.cvtColor(np.asarray(h), cv2.COLOR_RGB2BGR)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90); buf.seek(0)
    yield "JPEG90", cv2.cvtColor(np.asarray(Image.open(buf).convert("RGB")), cv2.COLOR_RGB2BGR)

src_emb = {}
for f in sorted(glob.glob(f"{SRC}/*.png")):
    src_emb[os.path.basename(f)[:-4]] = emb(cv2.imread(f))

print(f"{'TAG':5s} {'공격 내부 s_id':>14s} | {'독립 측정 cos':>13s} {'리사이즈':>9s} {'JPEG90':>8s}")
print("                        (낮을수록 교란 성공)")
for tag in TAGS:
    js = sorted(glob.glob(f"{E}/tau/{tag}/*.json"))
    if not js:
        continue
    internal = np.mean([json.load(open(f))["s_id"] for f in js])
    cols = {k: [] for k in ("원본", "리사이즈", "JPEG90")}
    for f in js:
        sid = os.path.basename(f)[:-5]
        p = f"{E}/tau/{tag}/{sid}.png"
        if not os.path.exists(p) or src_emb.get(sid) is None:
            continue
        for name, bgr in variants(p):
            e = emb(bgr)
            if e is not None:
                cols[name].append(float(e @ src_emb[sid]))
    print(f"{tag:5s} {internal:14.3f} | {np.mean(cols['원본']):13.3f} "
          f"{np.mean(cols['리사이즈']):9.3f} {np.mean(cols['JPEG90']):8.3f}")
