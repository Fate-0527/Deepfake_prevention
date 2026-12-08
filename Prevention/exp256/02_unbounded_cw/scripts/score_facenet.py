# -*- coding: utf-8 -*-
"""ArcFace 계열이 아닌 독립 평가자(FaceNet / InceptionResnetV1, VGGFace2 학습)로 CIDR 재측정.
공격은 w600k_r50(ArcFace 계열)을 최적화하고 평가는 glintr100(역시 ArcFace 계열)이므로
ID 축의 우위가 계열 상관 때문인지 가릴 필요가 있다. 구조·손실·학습셋이 모두 다른
FaceNet 으로 같은 순위가 나오면 계열 artifact 가 아니다.
  ISM  = cos(FaceNet(소스 원본), FaceNet(보호본 스왑))
  CIDR = max(0, 1 - (1-ISM_clean)/(1-ISM_prot))
"""
import os, sys, glob, json
import numpy as np, torch, cv2
from facenet_pytorch import MTCNN, InceptionResnetV1

E = "/data2/deepfake/exp256"
M = sys.argv[1]
TAGS = sys.argv[2:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
mtcnn = MTCNN(image_size=160, margin=0, device=dev, selection_method="largest")
net = InceptionResnetV1(pretrained="vggface2").eval().to(dev)

def emb(p):
    im = cv2.imread(p)
    if im is None: return None
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        f = mtcnn(rgb)
        if f is None: return None
        v = net(f.unsqueeze(0).to(dev))[0]
    return (v / v.norm()).cpu().numpy()

SRC = f"{E}/pilot/src256"
def ism(swap_dir):
    out = []
    for p in sorted(glob.glob(f"{swap_dir}/*.png")):
        b = os.path.basename(p)
        a = emb(f"{SRC}/{b}")
        if a is None: continue
        c = emb(p)
        if c is None:
            out.append(0.0); continue      # 얼굴 미검출 = 신원 소실로 간주
        out.append(float(a @ c))
    return out

base = ism(f"{E}/tau_swaps/{M}/clean")
ic = float(np.mean(base))
print(f"[{M}] FaceNet clean ISM {ic:.4f} (n={len(base)})")
print(f"{'TAG':12s} {'n':>3s} {'ISM↓':>7s} {'±SE':>6s} {'CIDR↑':>7s}")
rows = []
for t in TAGS:
    d = f"{E}/tau_swaps/{M}/{t}"
    if not os.path.isdir(d): continue
    v = ism(d)
    if not v: continue
    m = float(np.mean(v)); se = float(np.std(v, ddof=1) / np.sqrt(len(v)))
    cidr = max(0.0, 1 - (1 - ic) / (1 - m)) if m < 1 else 0.0
    print(f"{t:12s} {len(v):3d} {m:7.4f} {se:6.4f} {cidr:7.4f}")
    rows.append(dict(tag=t, n=len(v), ism=m, se=se, cidr=cidr))
json.dump(dict(model=M, ism_clean=ic, rows=rows),
          open(f"{E}/results/facenet_{M}.json", "w"), indent=1)
