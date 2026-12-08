# -*- coding: utf-8 -*-
"""보호본 소스 이미지가 '평가자 눈에' 얼마나 원본과 같은 사람인가.
사용: score_src_eval.py <ids_file> [--extra 이름=경로패턴 ...] [--tag 이름]

  s_eval = cos( FR(원본 소스), FR(보호본 소스) )
평가 경로는 공격이 쓰는 고정 kps 가 아니라 **평가자 자신의 검출기**로 키포인트를
다시 뽑아 정렬한다. 공격의 s_id 가 낮아도 이 값이 높으면 정렬 과적합이다.
표 3(Acc@k)의 연속값 버전이라 3장 파일럿에서도 쓸 수 있다.
"""
import os, sys, csv
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, cv2

E = "/data2/deepfake/exp256"; P = "/data2/deepfake/DeepFake_Prevention/Prevention"
IDS = sys.argv[1]
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "srceval"
ids = [l.strip() for l in open(IDS) if l.strip()]
C20 = f"{E}/runs/confirm20/out/main"
CONDS = [("Clean(원본)",      E + "/src256/celeba/{i}.png"),
         ("DF-RAP",           E + "/prot/celeba/dfrap/{i}.png"),
         ("FaceShield e8",    E + "/prot/celeba/fs8/{i}.png"),
         ("FaceShield e12",   E + "/prot/celeba/fs12/{i}.png"),
         ("Initiative",       E + "/prot/celeba/init/{i}.png"),
         ("Anti-Forgery",     E + "/prot/celeba/anti/{i}.png"),
         ("Ours t0.85/0.75",  C20 + "/C_V085_I075/{i}.png"),
         ("Ours t0.75/0.70",  C20 + "/C_V075_I070/{i}.png"),
         ("Ours t0.70/0.65",  C20 + "/C_V070_I065/{i}.png"),
         ("Ours t0.65/0.65",  C20 + "/C_V065_I065/{i}.png")]
for a in sys.argv[2:]:
    if a.startswith("--extra="):
        n, _, pat = a[len("--extra="):].partition("=")
        CONDS.append((n, pat))
SRC = E + "/src256/celeba/{i}.png"

from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root=f"{P}/Instant/InstantID-faceswap",
                   providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05
from deepface import DeepFace
DeepFace.build_model("VGG-Face")

def embs(p):
    im = cv2.imread(p)
    if im is None: return None, None, None
    fs = app.get(im)
    if not fs: return None, None, None
    f = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    a = f.embedding / np.linalg.norm(f.embedding)
    x1, y1, x2, y2 = f.bbox
    cx, cy, w, h = (x1+x2)/2, (y1+y2)/2, (x2-x1)*1.3, (y2-y1)*1.3
    H, W = im.shape[:2]
    crop = im[max(0,int(cy-h/2)):min(H,int(cy+h/2)), max(0,int(cx-w/2)):min(W,int(cx+w/2))]
    v = None
    if crop.size:
        try:
            v = np.array(DeepFace.represent(img_path=cv2.resize(crop, (224, 224))[:, :, ::-1],
                                            model_name="VGG-Face", detector_backend="skip",
                                            enforce_detection=False)[0]["embedding"])
            v = v / np.linalg.norm(v)
        except Exception: v = None
    return a, v, f.kps.astype(np.float32)

base = {i: embs(SRC.format(i=i)) for i in ids}
rows, out = [], []
def W(s=""): out.append(s); print(s, flush=True)
W(f"# 보호본 소스의 평가자 기준 신원 유사도 — 이미지 {len(ids)}장")
W("s_eval = cos(원본 소스, 보호본 소스).  평가자가 키포인트를 다시 검출해 정렬한다.")
W("낮을수록 소스 신원이 잘 가려진 것. kps이동 = 평가자 검출 키포인트의 평균 이동량(화소).")
W()
W("```")
W(f"{'Method':18s}{'ArcF s_eval↓':>14s}{'VGGF s_eval↓':>14s}{'kps이동':>9s}{'미검출':>7s}")
for name, pat in CONDS:
    A, V, K, miss = [], [], [], 0
    for i in ids:
        p = pat.format(i=i)
        if not os.path.exists(p): continue
        sa, sv, sk = base[i]
        pa, pv, pk = embs(p)
        if pa is None: miss += 1; continue
        if sa is not None: A.append(float(sa @ pa))
        if sv is not None and pv is not None: V.append(float(sv @ pv))
        if sk is not None and pk is not None: K.append(float(np.linalg.norm(pk - sk, axis=1).mean()))
    if not A: continue
    W(f"{name:18s}{np.mean(A):14.4f}{(np.mean(V) if V else float('nan')):14.4f}"
      f"{(np.mean(K) if K else float('nan')):9.2f}{miss:7d}")
    rows.append([name, len(A), f"{np.mean(A):.4f}", f"{np.mean(V):.4f}" if V else "",
                 f"{np.mean(K):.3f}" if K else "", miss])
W("```")
with open(f"{E}/results/{TAG}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cond","n","arc_s_eval","vgg_s_eval","kps_shift_px","nodetect"]); w.writerows(rows)
open(f"{E}/results/{TAG}.md", "w").write("\n".join(out) + "\n")
print(f"\n-> {E}/results/{TAG}.csv")
