# -*- coding: utf-8 -*-
"""FaceNet(InceptionResnetV1, VGGFace2 학습) 의 동일인 판정 임계값을 구해
results/fr_threshold.json 에 "FaceNet" 항목으로 추가한다.
갤러리·표본은 calc_fr_threshold.py 와 동일(같은 시드·같은 신원 선정)해야 비교가 된다.
사용: calc_fr_threshold_facenet.py [이미지수]
"""
import os, sys, json, random, warnings
import numpy as np, torch
from PIL import Image
warnings.filterwarnings("ignore")
from facenet_pytorch import MTCNN, InceptionResnetV1

E = "/data2/deepfake/exp256"; HQ = "/data2/FaceDataset/CelebA_HQ"
NIMG = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
random.seed(7730)                                   # calc_fr_threshold.py 와 같은 시드
dev = "cuda" if torch.cuda.is_available() else "cpu"
mtcnn = MTCNN(image_size=160, margin=0, device=dev, selection_method="largest")
net = InceptionResnetV1(pretrained="vggface2").eval().to(dev)

ident = {}
for ln in open(f"{HQ}/identity_CelebA.txt"):
    f, i = ln.split(); ident[f] = int(i)
hq2id = {}
for ln in open(f"{HQ}/CelebA-HQ-to-CelebA-mapping.txt").readlines()[1:]:
    p = ln.split()
    if len(p) >= 3 and p[2] in ident: hq2id[f"img{int(p[0]):08d}"] = ident[p[2]]
ours = set(f[:-4] for f in os.listdir(f"{E}/src256/celeba") if f.endswith(".png"))
by_id = {}
for sid, pid in hq2id.items():
    if sid in ours: continue
    by_id.setdefault(pid, []).append(sid)
multi = {p: sorted(v) for p, v in by_id.items() if len(v) >= 2}
pids = sorted(multi); random.shuffle(pids)
sel, n = {}, 0
for p in pids:
    v = multi[p][:6]
    if n + len(v) > NIMG: continue
    sel[p] = v; n += len(v)
    if n >= NIMG: break
print(f"신원 {len(sel)}명 / 이미지 {n}장", flush=True)

def load256(sid):
    for ext in (".jpeg", ".jpg", ".png"):
        p = f"{HQ}/1024/{sid}{ext}"
        if os.path.exists(p):
            return np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR))
    return None

emb, lab, done = {}, {}, 0
for pid, sids in sel.items():
    for sid in sids:
        rgb = load256(sid)
        if rgb is None: continue
        with torch.no_grad():
            f = mtcnn(rgb)
            if f is not None:
                v = net(f.unsqueeze(0).to(dev))[0]
                emb[sid] = (v / v.norm()).cpu().numpy()
        lab[sid] = pid; done += 1
        if done % 500 == 0: print(f"  {done}/{n}", flush=True)
print(f"임베딩 {len(emb)} (검출 실패 {done-len(emb)})", flush=True)

byp = {}
for s in emb: byp.setdefault(lab[s], []).append(s)
gen = [float(emb[v[i]] @ emb[v[j]]) for v in byp.values() for i in range(len(v)) for j in range(i+1, len(v))]
keys = list(emb); imp = []
target = min(400000, len(keys)*(len(keys)-1)//2); tries = 0
while len(imp) < target and tries < target*4:
    a, b = random.choice(keys), random.choice(keys); tries += 1
    if lab[a] != lab[b]: imp.append(float(emb[a] @ emb[b]))
gen, imp = np.array(gen), np.array(imp)
out = {"n_genuine": len(gen), "n_impostor": len(imp),
       "genuine_mean": float(gen.mean()), "impostor_mean": float(imp.mean())}
si = np.sort(imp)[::-1]
for far in (0.10, 0.01, 0.001):
    k = max(0, int(round(far*len(si)))-1); th = float(si[k])
    out[f"FAR={far*100:g}%"] = {"th": th, "FRR": float((gen < th).mean())}
lo, hi = -1.0, 1.0
for _ in range(60):
    m = (lo+hi)/2
    if float((imp >= m).mean()) > float((gen < m).mean()): lo = m
    else: hi = m
th = (lo+hi)/2
out["EER"] = {"th": float(th), "FAR": float((imp >= th).mean()), "FRR": float((gen < th).mean())}
print(f"\n=== FaceNet ===  genuine {len(gen)}쌍 (평균 {gen.mean():.3f}) / impostor {len(imp)}쌍 (평균 {imp.mean():.3f})")
print(f"  EER       th={out['EER']['th']:.4f}  FAR={out['EER']['FAR']*100:.2f}%  FRR={out['EER']['FRR']*100:.2f}%")
for k in ("FAR=10%", "FAR=1%", "FAR=0.1%"):
    print(f"  {k:9s} th={out[k]['th']:.4f}  FRR={out[k]['FRR']*100:.2f}%")
p = f"{E}/results/fr_threshold.json"
j = json.load(open(p)); j["FaceNet"] = out
j["_meta"]["facenet"] = "facenet_pytorch InceptionResnetV1(vggface2) + MTCNN(image_size=160, margin=0, largest)"
json.dump(j, open(p, "w"), ensure_ascii=False, indent=1)
print(f"\n-> {p} 에 FaceNet 추가")
