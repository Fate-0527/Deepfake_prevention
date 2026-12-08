# -*- coding: utf-8 -*-
"""NullSwap 표 2 형식: 보호된 소스 이미지의 신원 인식 정확도 (Acc@1 / Acc@5).
사용: score_identification.py <ids_file> [--gallery 3000] [--tag 이름]

CelebA-HQ 신원 레이블로 닫힌집합 식별을 한다.
  갤러리 = CelebA-HQ 원본 (1024 -> PIL BILINEAR 256, src256 과 같은 방식)
           프로브 본인 이미지는 제외(LOO). 같은 신원의 다른 이미지가 반드시 1장 이상 들어간다.
  프로브 = 각 방어의 보호본 소스 이미지
  Acc@k  = 코사인 상위 k 개 갤러리 이미지 중 같은 신원이 있는 비율
인코더: ArcFace(antelopev2/glintr100), VGG-Face(deepface, 4096차원)
  두 인코더 모두 insightface 가 검출한 같은 얼굴을 쓴다. ArcFace 는 자체 정렬 112,
  VGG-Face 는 bbox 1.3배 확대 crop 224 (deepface detector_backend=skip).
"""
import os, sys, json, random
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, cv2
from PIL import Image

E = "/data2/deepfake/exp256"
P = "/data2/deepfake/DeepFake_Prevention/Prevention"
D = "/data2/FaceDataset/CelebA_HQ"
IDS = sys.argv[1]
NGAL = int(sys.argv[sys.argv.index("--gallery") + 1]) if "--gallery" in sys.argv else 3000
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "ident"
CACHE = f"{E}/results/{TAG}_emb.npz"

probes = [l.strip() for l in open(IDS) if l.strip()]

CONDS = [("Clean",           E + "/src256/celeba/{i}.png"),
         ("DF-RAP",          E + "/prot/celeba/dfrap/{i}.png"),
         ("FaceShield e8",   E + "/prot/celeba/fs8/{i}.png"),
         ("FaceShield e12",  E + "/prot/celeba/fs12/{i}.png"),
         ("Initiative",      E + "/prot/celeba/init/{i}.png"),
         ("Anti-Forgery",    E + "/prot/celeba/anti/{i}.png"),
         ("Ours t0.85/0.75", E + "/runs/confirm20/out/main/C_V085_I075/{i}.png"),
         ("Ours t0.75/0.70", E + "/runs/confirm20/out/main/C_V075_I070/{i}.png"),
         ("Ours t0.70/0.65", E + "/runs/confirm20/out/main/C_V070_I065/{i}.png"),
         ("Ours t0.65/0.65", E + "/runs/confirm20/out/main/C_V065_I065/{i}.png")]

# ── 신원 레이블 ───────────────────────────────────────────────────────────
m = {}
for l in open(f"{D}/CelebA-HQ-to-CelebA-mapping.txt").read().splitlines()[1:]:
    p = l.split()
    if len(p) >= 3: m[int(p[0])] = p[2]
ident = dict(l.split() for l in open(f"{D}/identity_CelebA.txt"))
hq2id = {k: int(ident[v]) for k, v in m.items() if v in ident}
from collections import Counter, defaultdict
cnt = Counter(hq2id.values())
byid = defaultdict(list)
for k, v in hq2id.items(): byid[v].append(k)

pidx = [int(s[3:]) for s in probes]
pids = [hq2id[k] for k in pidx]
assert all(cnt[i] >= 2 for i in pids), "싱글턴 신원이 섞였다 — LOO 불가"

gal = set()
for k, i in zip(pidx, pids):
    gal |= {x for x in byid[i] if x != k}                 # 같은 신원의 다른 이미지 (LOO)
need = NGAL - len(gal)
pool = [k for k, i in hq2id.items() if cnt[i] >= 2 and k not in gal and k not in pidx]
random.Random(7730).shuffle(pool)
gal = sorted(gal | set(pool[:max(0, need)]))
print(f"갤러리 {len(gal)}장 (프로브 신원의 짝 {sum(1 for g in gal if hq2id[g] in set(pids))}장 포함), 프로브 {len(probes)}장", flush=True)

# ── 인코더 ────────────────────────────────────────────────────────────────
from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root=f"{P}/Instant/InstantID-faceswap",
                   providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05
from deepface import DeepFace
DeepFace.build_model("VGG-Face")

def embs(bgr):
    """한 이미지에서 ArcFace / VGG-Face 임베딩을 같이 뽑는다."""
    fs = app.get(bgr)
    if not fs: return None, None
    f = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    a = f.embedding / np.linalg.norm(f.embedding)
    x1, y1, x2, y2 = f.bbox
    cx, cy, w, h = (x1+x2)/2, (y1+y2)/2, (x2-x1)*1.3, (y2-y1)*1.3
    H, W = bgr.shape[:2]
    X1, Y1 = max(0, int(cx-w/2)), max(0, int(cy-h/2))
    X2, Y2 = min(W, int(cx+w/2)), min(H, int(cy+h/2))
    crop = bgr[Y1:Y2, X1:X2]
    if crop.size == 0: return a, None
    crop = cv2.resize(crop, (224, 224))[:, :, ::-1]
    try:
        v = np.array(DeepFace.represent(img_path=crop, model_name="VGG-Face",
                                        detector_backend="skip", enforce_detection=False)[0]["embedding"])
        v = v / np.linalg.norm(v)
    except Exception:
        v = None
    return a, v

def load256(hq):
    return cv2.cvtColor(np.asarray(Image.open(f"{D}/1024/img{hq:08d}.jpeg").convert("RGB")
                                   .resize((256, 256), Image.BILINEAR)), cv2.COLOR_RGB2BGR)

# ── 갤러리 임베딩 (캐시) ──────────────────────────────────────────────────
if os.path.exists(CACHE):
    z = np.load(CACHE); GA, GV, gkeep = z["GA"], z["GV"], list(z["gkeep"])
    print(f"갤러리 캐시 사용: {len(gkeep)}장", flush=True)
else:
    GA, GV, gkeep = [], [], []
    for n, g in enumerate(gal):
        a, v = embs(load256(g))
        if a is not None and v is not None:
            GA.append(a); GV.append(v); gkeep.append(g)
        if (n + 1) % 250 == 0: print(f"  갤러리 {n+1}/{len(gal)}", flush=True)
    GA, GV = np.array(GA), np.array(GV)
    np.savez(CACHE, GA=GA, GV=GV, gkeep=np.array(gkeep))
    print(f"갤러리 임베딩 완료: {len(gkeep)}/{len(gal)}장 (검출 실패 {len(gal)-len(gkeep)})", flush=True)
glab = np.array([hq2id[g] for g in gkeep])

# ── 조건별 Acc ────────────────────────────────────────────────────────────
def acc(Gmat, q, true_id, self_hq):
    mask = np.array([g != self_hq for g in gkeep])        # 본인 이미지는 갤러리에서 뺀다
    sims = Gmat[mask] @ q
    lab = glab[mask]
    top = np.argsort(-sims)[:5]
    return float(lab[top[0]] == true_id), float((lab[top] == true_id).any())

rows, out = [], []
def W(s=""): out.append(s); print(s, flush=True)
W(f"# [표] 보호된 소스 이미지의 신원 인식 — 갤러리 {len(gkeep)}장 / 프로브 {len(probes)}장")
W()
W("```")
W(f"{'Method':18s}{'ArcFace Acc@5↓':>16s}{'Acc@1↓':>9s}{'VGG-Face Acc@5↓':>17s}{'Acc@1↓':>9s}{'미검출':>8s}")
for name, pat in CONDS:
    a5 = a1 = v5 = v1 = 0; n = 0; miss = 0
    for s, k, tid in zip(probes, pidx, pids):
        p = pat.format(i=s)
        if not os.path.exists(p): continue
        im = cv2.imread(p)
        a, v = embs(im)
        if a is None or v is None: miss += 1; continue
        x1, x5 = acc(GA, a, tid, k); y1, y5 = acc(GV, v, tid, k)
        a1 += x1; a5 += x5; v1 += y1; v5 += y5; n += 1
    if not n: continue
    W(f"{name:18s}{a5/n:16.3f}{a1/n:9.3f}{v5/n:17.3f}{v1/n:9.3f}{miss:8d}")
    rows.append([name, n, f"{a5/n:.4f}", f"{a1/n:.4f}", f"{v5/n:.4f}", f"{v1/n:.4f}", miss])
W("```")
import csv
with open(f"{E}/results/{TAG}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cond", "n", "arc_acc5", "arc_acc1", "vgg_acc5", "vgg_acc1", "nodetect"]); w.writerows(rows)
open(f"{E}/results/{TAG}.md", "w").write("\n".join(out) + "\n")
print(f"\n-> {E}/results/{TAG}.csv , {TAG}.md")
