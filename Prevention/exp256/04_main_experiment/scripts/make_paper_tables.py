# -*- coding: utf-8 -*-
"""논문 표 1·2·3 형식 그대로 표를 만든다.  사용: make_paper_tables.py <태그> [--enc ArcFace,FaceNet]

쓰는 지표는 논문에 이미 있는 것만이다.
  표 1  보호본 자체   : PSNR↑  SSIM↑  LPIPS↓          (원본 ↔ 보호본)
  표 3  모델별       : L2↑  ISM↓  PSNR↓  CIDR↑       (L2·PSNR 은 원본 합성 ↔ 보호본 합성,
                                                       ISM·CIDR 은 소스 ↔ 보호본 합성)
  표 2  인코더별 ISM : ArcF↓  VGGF↓                    (VGGF = FaceNet/InceptionResnetV1, VGGFace2 학습)
DCR·DSR·PSR 은 논문에 없는 지표라 싣지 않는다.
"""
import sys, csv, os
from collections import defaultdict

E = "/data2/deepfake/exp256"
TAG = sys.argv[1]
ENCS = (sys.argv[sys.argv.index("--enc") + 1].split(",") if "--enc" in sys.argv else ["ArcFace", "FaceNet"])
LABEL = {"ArcFace": "ArcF", "FaceNet": "VGGF", "IR-SE50": "IRSE"}
ORDER = ["(clean)", "DF-RAP", "FaceShield e8", "FaceShield e12", "Initiative", "Anti-Forgery",
         "Ours τ0.85/0.75", "Ours τ0.75/0.70", "Ours τ0.70/0.65", "Ours τ0.65/0.65"]
MODELS = ["qwen2509", "qwen2511", "klein4b", "klein9b"]

def rows(p):
    with open(p) as f: return [r for r in csv.DictReader(f) if r.get("model") in MODELS]

dis = {(r["cond"], r["model"]): r for r in rows(f"{E}/results/{TAG}_disrupt.csv")}
idn = defaultdict(dict)
for r in rows(f"{E}/results/{TAG}_identity.csv"):
    idn[r["encoder"]][(r["cond"], r["model"])] = r

qual = {}
qp = f"{E}/results/quality_confirm20.csv"
if os.path.exists(qp):
    with open(qp) as f:
        for r in csv.DictReader(f): qual[r["cond"]] = r

models = [m for m in MODELS if any(k[1] == m for k in dis)]
conds  = [c for c in ORDER if any(k[0] == c for k in dis) or c == "(clean)"]
out = []
def P(s=""): out.append(s); print(s)

P(f"# 논문 표 형식 — 태그 {TAG}, 모델 {len(models)}종, 이미지 20장")
P()
P("## [표 1] 보호본의 시각 품질 (원본 ↔ 보호본)")
P("```")
P(f"{'Method':18s} {'PSNR↑':>7s} {'SSIM↑':>7s} {'LPIPS↓':>7s}")
for c in conds:
    q = qual.get(c)
    if q: P(f"{c:18s} {float(q['PSNR']):7.2f} {float(q['SSIM']):7.4f} {float(q['LPIPS']):7.4f}")
P("```")
P()
P("## [표 3] 원본 소스와 보호본 합성의 성능 차이")
P("L2↑·PSNR↓ 는 원본 합성 ↔ 보호본 합성, ISM↓·CIDR↑ 는 소스 ↔ 보호본 합성")
for enc in ENCS:
    if enc not in idn: continue
    P(f"\n### 인코더 {enc}")
    P("```")
    P(" " * 18 + "".join(f"{m:^30s}" for m in models))
    P(f"{'Method':18s}" + "".join(f"{'L2↑':>7s}{'ISM↓':>8s}{'PSNR↓':>7s}{'CIDR↑':>8s}" for _ in models))
    for c in conds:
        line = f"{c:18s}"
        for m in models:
            d, i = dis.get((c, m)), idn[enc].get((c, m))
            if c == "(clean)":
                line += f"{0:7.3f}{float(i['ISM']):8.3f}{'–':>7s}{0:8.3f}" if i else " " * 30
            elif d and i:
                line += f"{float(d['L2']):7.3f}{float(i['ISM']):8.3f}{float(d['PSNR']):7.2f}{float(i['CIDR']):8.3f}"
            else:
                line += " " * 30
        P(line)
    P("```")
P()
P("## [표 2] 보호본 합성의 신원 유사도 (ISM↓)")
P("```")
hdr = f"{'Model':10s}"
for c in conds:
    if c == "(clean)": continue
    hdr += f"{c[:13]:^18s}"
P(hdr)
P(" " * 10 + "".join(f"{LABEL.get(e,e)+'↓':>9s}" for c in conds if c != "(clean)" for e in ENCS))
for m in models:
    line = f"{m:10s}"
    for c in conds:
        if c == "(clean)": continue
        for e in ENCS:
            r = idn.get(e, {}).get((c, m))
            line += f"{float(r['ISM']):9.3f}" if r else f"{'–':>9s}"
    P(line)
line = f"{'Average':10s}"
for c in conds:
    if c == "(clean)": continue
    for e in ENCS:
        v = [float(idn[e][(c, m)]["ISM"]) for m in models if (c, m) in idn.get(e, {})]
        line += f"{sum(v)/len(v):9.3f}" if v else f"{'–':>9s}"
P(line)
P("```")

open(f"{E}/results/{TAG}_paper_tables.md", "w").write("\n".join(out) + "\n")
print(f"\n-> {E}/results/{TAG}_paper_tables.md")
