# -*- coding: utf-8 -*-
"""평가 인코더의 동일인 판정 임계값을 CelebA-HQ 신원으로 직접 구한다.

score_all.py 의 TH=0.28 은 출처 기록이 없어 쓸 수 없다. EER 과 FAR 운용점을
genuine/impostor 분포에서 유도한다.

전처리는 채점기(score_cidr_cells.py)와 정확히 같게 맞춘다. 갤러리 이미지는
src256 과 같은 방식(1024 jpeg -> bilinear -> 256)으로 만든다.
우리 실험 200장은 순환을 피하려고 제외한다.

사용: calc_fr_threshold.py [이미지수]
"""
import os, sys, json, random, warnings
import numpy as np, cv2
from PIL import Image
warnings.filterwarnings("ignore")

E   = "/data2/deepfake/exp256"
HQ  = "/data2/FaceDataset/CelebA_HQ"
IR  = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
IRSE= "/data2/deepfake/DeepFake_Prevention/Prevention/REFace/Other_dependencies/arcface/model_ir_se50.pth"
NIMG = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
random.seed(7730)

# ── 신원 표 ────────────────────────────────────────────────────────────────
ident = {}
for ln in open(f"{HQ}/identity_CelebA.txt"):
    f, i = ln.split()
    ident[f] = int(i)
hq2id = {}
for ln in open(f"{HQ}/CelebA-HQ-to-CelebA-mapping.txt").readlines()[1:]:
    p = ln.split()
    if len(p) >= 3 and p[2] in ident:
        hq2id[f"img{int(p[0]):08d}"] = ident[p[2]]

ours = set(f[:-4] for f in os.listdir(f"{E}/src256/celeba") if f.endswith(".png"))
by_id = {}
for sid, pid in hq2id.items():
    if sid in ours:                      # 순환 방지: 우리 200장 제외
        continue
    by_id.setdefault(pid, []).append(sid)
multi = {p: sorted(v) for p, v in by_id.items() if len(v) >= 2}

# 이미지 수 상한을 지키며 신원을 담는다
pids = sorted(multi, key=lambda p: -len(multi[p]))
random.shuffle(pids)
sel, n = {}, 0
for p in pids:
    v = multi[p][:6]                     # 한 신원이 과대표되지 않게 6장 상한
    if n + len(v) > NIMG: continue
    sel[p] = v; n += len(v)
    if n >= NIMG: break
print(f"신원 {len(sel)}명 / 이미지 {n}장 (전체 신원 {len(by_id)}, 2장 이상 {len(multi)})", flush=True)

# ── 인코더 (채점기와 동일) ─────────────────────────────────────────────────
from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05

import torch, sys as _s
_s.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/REFace")
from src.Face_models.encoders.model_irse import Backbone
net = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode="ir_se")
net.load_state_dict(torch.load(IRSE, map_location="cpu")); net.eval()

def load256(sid):
    """src256 과 같은 경로: 1024 jpeg -> bilinear -> 256 (검증: L1 0.000)"""
    for ext in (".jpeg", ".jpg", ".png"):
        p = f"{HQ}/1024/{sid}{ext}"
        if os.path.exists(p):
            return np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR))
    return None

def emb_arc(rgb):
    fs = app.get(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not fs: return None
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    return b.embedding / np.linalg.norm(b.embedding)

def emb_irse(rgb):
    im = rgb[35:223, 32:220]                        # 채점기와 같은 고정 크롭
    im = cv2.resize(im, (112, 112)).astype(np.float32) / 255.
    t = torch.from_numpy(im.transpose(2, 0, 1).copy())[None]
    with torch.no_grad():
        v = net((t - 0.5) / 0.5)[0][0].numpy()
    return v / np.linalg.norm(v)

A, I, lab = {}, {}, {}
done = 0
for pid, sids in sel.items():
    for sid in sids:
        rgb = load256(sid)
        if rgb is None: continue
        a, b = emb_arc(rgb), emb_irse(rgb)
        if a is not None: A[sid] = a
        if b is not None: I[sid] = b
        lab[sid] = pid
        done += 1
        if done % 250 == 0: print(f"  {done}/{n}", flush=True)
print(f"임베딩 완료: ArcFace {len(A)} / IR-SE50 {len(I)}", flush=True)

# ── genuine / impostor ─────────────────────────────────────────────────────
def pairs(emb):
    byp = {}
    for s in emb: byp.setdefault(lab[s], []).append(s)
    gen = []
    for p, v in byp.items():
        for i in range(len(v)):
            for j in range(i+1, len(v)):
                gen.append(float(emb[v[i]] @ emb[v[j]]))
    keys = list(emb)
    imp, tries = [], 0
    target = min(400000, len(keys)*(len(keys)-1)//2)
    while len(imp) < target and tries < target*4:
        a, b = random.choice(keys), random.choice(keys)
        tries += 1
        if lab[a] != lab[b]:
            imp.append(float(emb[a] @ emb[b]))
    return np.array(gen), np.array(imp)

def operating(gen, imp):
    """FAR = impostor 가 임계값 이상일 비율, FRR = genuine 이 미만일 비율"""
    out = {}
    si = np.sort(imp)[::-1]
    for far in (0.10, 0.01, 0.001):
        k = max(0, int(round(far * len(si))) - 1)
        th = float(si[k])
        out[f"FAR={far*100:g}%"] = {"th": th, "FRR": float((gen < th).mean())}
    lo, hi = -1.0, 1.0
    for _ in range(60):                   # EER: FAR == FRR
        m = (lo + hi) / 2
        if float((imp >= m).mean()) > float((gen < m).mean()): lo = m
        else: hi = m
    th = (lo + hi) / 2
    out["EER"] = {"th": float(th), "FAR": float((imp >= th).mean()),
                  "FRR": float((gen < th).mean())}
    return out

res = {}
for nm, emb in (("ArcFace", A), ("IR-SE50", I)):
    g, p = pairs(emb)
    res[nm] = {"n_genuine": len(g), "n_impostor": len(p),
               "genuine_mean": float(g.mean()), "impostor_mean": float(p.mean()),
               **operating(g, p)}
    print(f"\n=== {nm} ===  genuine {len(g)}쌍 (평균 {g.mean():.3f}) / "
          f"impostor {len(p)}쌍 (평균 {p.mean():.3f})")
    e = res[nm]["EER"]
    print(f"  EER       th={e['th']:.4f}  FAR={e['FAR']*100:.2f}%  FRR={e['FRR']*100:.2f}%")
    for k in ("FAR=10%", "FAR=1%", "FAR=0.1%"):
        v = res[nm][k]
        print(f"  {k:9s} th={v['th']:.4f}  FRR={v['FRR']*100:.2f}%")

res["_meta"] = {"n_identities": len(sel), "n_images": n, "images_excluded": sorted(ours),
                "preprocess": "1024 jpeg -> PIL bilinear -> 256 (src256 과 동일, 검증 L1 0.000)",
                "arcface": "insightface antelopev2 glintr100, det_thresh 0.05",
                "irse50": "REFace model_ir_se50.pth, 고정 크롭 [35:223,32:220] -> 112",
                "seed": 7730}
json.dump(res, open(f"{E}/results/fr_threshold.json", "w"), ensure_ascii=False, indent=1)
print(f"\n-> {E}/results/fr_threshold.json")
