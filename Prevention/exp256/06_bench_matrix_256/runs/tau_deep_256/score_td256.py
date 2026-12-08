# -*- coding: utf-8 -*-
"""tau_deep_256 파일럿 채점 — 8조건 x 5장 x 2모델.
지표: (1) 원본합성 vs 보호본합성  (2) 소스 vs 보호본합성(ISM)  (3) 보호본합성 신원인식률  (4) CIDR"""
import os, csv, json
import numpy as np, cv2
from insightface.app import FaceAnalysis

E  = "/data2/deepfake/exp256"
R  = f"{E}/runs/tau_deep_256"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
TH = 0.238                      # ArcFace antelopev2 FAR 0.1%

app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05

_c = {}
def emb(p):
    if p in _c: return _c[p]
    v = None
    im = cv2.imread(p) if os.path.exists(p) else None
    if im is not None:
        f = app.get(im)
        if f:
            b = max(f, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            v = b.embedding / np.linalg.norm(b.embedding)
    _c[p] = v; return v

def cos(a, b):
    return None if (a is None or b is None) else float(a @ b)

def psnr(p, q):
    A = cv2.imread(p); B = cv2.imread(q)
    if A is None or B is None: return None
    if A.shape != B.shape: B = cv2.resize(B, (A.shape[1], A.shape[0]), cv2.INTER_AREA)
    m = ((A.astype(float)-B.astype(float))**2).mean()
    return 99.0 if m <= 1e-12 else float(10*np.log10(255.0**2/m))

IDS   = [l.strip() for l in open(f"{R}/ids_main.txt") if l.strip()]
CONDS = [("T065","기존 0.65/0.65","eot"), ("A_V50","A 0.50/0.65","td"),
         ("B_V35","B 0.35/0.65","td"),    ("C_V20","C 0.20/0.65","td"),
         ("D_I35","D 0.65/0.35","td"),    ("E_V35I35","E 0.35/0.35","td"),
         ("F_V20I20","F 0.20/0.20","td")]
MODELS = ["qwen2511", "klein9b"]

tgt = {r[0]: r[2] for r in list(csv.reader(open(f"{E}/csv/clean_celeba.csv")))[1:]}

def prot_src(cond, kind, i):
    return (f"{E}/runs/eot_ablate/out/main/B_k4m25/{i}.png" if kind == "eot"
            else f"{R}/out/main/{cond}/{i}.png")

# ---- 0) 베이스라인 유효성: 원본합성이 소스 신원을 담았는가 ----
valid, ism_clean = {}, {}
for m in MODELS:
    for i in IDS:
        c = cos(emb(f"{E}/src256/celeba/{i}.png"), emb(f"{R}/swaps/{m}/{i}__clean.png"))
        ism_clean[(m,i)] = c
        valid[(m,i)] = (c is not None and c >= TH)

rows, raw = [], {}
for m in MODELS:
    vids = [i for i in IDS if valid[(m,i)]]
    for cond, lab, kind in CONDS:
        rec = []
        for i in vids:
            sp = f"{E}/src256/celeba/{i}.png"
            cs = f"{R}/swaps/{m}/{i}__clean.png"
            ps = f"{R}/swaps/{m}/{i}__{cond}.png"
            if not os.path.exists(ps): continue
            rec.append(dict(
                id      = i,
                ism_c   = ism_clean[(m,i)],                    # 소스 vs 원본합성
                ism_p   = cos(emb(sp), emb(ps)),               # (2) 소스 vs 보호본합성
                out_cos = cos(emb(cs), emb(ps)),               # (1) 원본합성 vs 보호본합성 (신원)
                out_psnr= psnr(cs, ps),                        # (1) 원본합성 vs 보호본합성 (화소)
                prot_psnr=psnr(sp, prot_src(cond, kind, i)),   # 보호본 비가시성
            ))
        raw[(m,cond)] = rec
        f = lambda k: [r[k] for r in rec if r[k] is not None]
        ic, ip = np.mean(f("ism_c")), np.mean(f("ism_p"))
        cidr_img = [max(0.0, 1-(1-r["ism_c"])/(1-r["ism_p"]))
                    for r in rec if r["ism_c"] is not None and r["ism_p"] is not None]
        rows.append(dict(model=m, cond=cond, lab=lab, n=len(rec),
                         ism_c=ic, ism_p=ip,
                         cidr=float(np.mean(cidr_img)) if cidr_img else None,
                         out_cos=float(np.mean(f("out_cos"))),
                         out_psnr=float(np.mean(f("out_psnr"))),
                         rec_rate=float(np.mean([1.0 if (r["ism_p"] is not None and r["ism_p"]>=TH) else 0.0 for r in rec])),
                         prot_psnr=float(np.mean(f("prot_psnr")))))

L = []
L.append("# tau_deep_256 파일럿 — 256 해상도 τ 심화 (n=5, CelebA-HQ 정본)\n")
L.append(f"- 유효성 기준: 원본합성이 소스 신원을 담아야 함 (ArcFace cos ≥ {TH}, FAR 0.1%)")
for m in MODELS:
    nv = sum(1 for i in IDS if valid[(m,i)])
    bad = [i for i in IDS if not valid[(m,i)]]
    L.append(f"- {m}: 유효 {nv}/{len(IDS)}장" + (f"  제외 {bad}" if bad else ""))
L.append("")
for m in MODELS:
    rs = [r for r in rows if r["model"] == m]
    L.append(f"\n## {m}   분모 clean ISM {rs[0]['ism_c']:.4f}\n")
    L.append("| 칸 | n | ①출력cos↓ | ①출력PSNR↓ | ②ISM↓ | ③인식률↓ | CIDR↑ | 보호본PSNR↑ |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rs:
        L.append(f"| {r['lab']} | {r['n']} | {r['out_cos']:.3f} | {r['out_psnr']:.2f} | "
                 f"{r['ism_p']:.4f} | {r['rec_rate']*100:.0f}% | "
                 f"{(f'{r[chr(99)+chr(105)+chr(100)+chr(114)]:.3f}' if r['cidr'] is not None else '–')} | {r['prot_psnr']:.2f} |")
L.append("\n\n## 장별 ISM (소스 vs 보호본합성)\n")
for m in MODELS:
    L.append(f"\n### {m}\n")
    hdr = [i.replace('img000000','') for i in IDS]
    L.append("| 칸 | " + " | ".join(hdr) + " |")
    L.append("|---" * (len(IDS)+1) + "|")
    L.append(f"| clean | " + " | ".join(
        (f"{ism_clean[(m,i)]:.3f}" if ism_clean[(m,i)] is not None else "–") for i in IDS) + " |")
    for cond, lab, _ in CONDS:
        d = {r["id"]: r for r in raw[(m,cond)]}
        L.append(f"| {lab} | " + " | ".join(
            (f"{d[i]['ism_p']:.3f}" if i in d and d[i]['ism_p'] is not None else "–") for i in IDS) + " |")

txt = "\n".join(L) + "\n"
open(f"{R}/RESULT.md","w").write(txt)
json.dump({"rows":rows,
           "raw":{f"{k[0]}|{k[1]}":v for k,v in raw.items()},
           "ism_clean":{f"{k[0]}|{k[1]}":v for k,v in ism_clean.items()}},
          open(f"{R}/RESULT.json","w"), ensure_ascii=False, indent=1)
print(txt)
