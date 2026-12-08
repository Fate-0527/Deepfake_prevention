# -*- coding: utf-8 -*-
"""irs256_p1 — FaceShield ε12 대비 승패 요약 (odeep256_p1/summarize_od.py 사본, 코드 그대로). cmp8_origdeep metrics.json(build_metrics 형식)만 읽는다.
사용: summarize_od.py <metrics.json> <out.md>   (출력이 있으면 거부)
지표(사용자 확정 0~3줄): 표1 보호본 PSNR·SSIM(↑) / 표2 합성 PSNR·SSIM(↓, clean 합성 대비) / 표3 ISM(↓)·CIDR(↑) / 표4 ArcFace·VGG-Face(↓).
승 = FS12 보다 엄격히 나음(표시 자릿수로 반올림해 비교 — 표와 같은 규칙: PSNR 2, SSIM 3, 나머지 3). 동률은 '='.
1장(n=1)이라 후보 판단용일 뿐이다."""
import json, sys, os
J, OUT = sys.argv[1], sys.argv[2]
if os.path.exists(OUT): sys.exit(f"출력이 이미 있음: {OUT}")
d = json.load(open(J)); A, Q = d["agg"], d["qual"]
M = [("simswap", "SimSwap"), ("blendswap", "BlendSwap"), ("uniface", "UniFace"), ("instantid", "InstantID"), ("diffswap", "DiffSwap"),
     ("diffface", "DiffFace"), ("qwen2509", "Qwen2509"), ("qwen2511", "Qwen2511"), ("klein4b", "Klein4B"), ("klein9b", "Klein9B")]
K = [("psnr", "합성PSNR", "min", 2), ("ssim", "합성SSIM", "min", 3), ("ism", "ISM", "min", 3), ("cidr", "CIDR", "max", 3),
     ("arc", "ArcF", "min", 3), ("vgg", "VGGF", "min", 3)]
defs = [g for g, _ in d["defs"] if g != "fs12"]; lab = dict(d["defs"])
def cmp(a, b, how, p):
    if a is None or b is None: return "?"
    a, b = round(a, p), round(b, p)
    if a == b: return "="
    return "W" if (a < b if how == "min" else a > b) else "L"
L = ["## FaceShield ε12 대비 승패 (1장 img00000025, n=1 — 후보 판단용)", "",
     "칸마다: 표 1(보호본 화질 2) + 10모델 × 6지표(표 2·3·4) = 62개 비교. W 승 · L 패 · = 동률.", "",
     "| 방법 | 표1 PSNR | 표1 SSIM | 승 | 패 | 동률 | 진 칸(모델:지표) |", "|---|---:|---:|---:|---:|---:|---|"]
f12 = Q.get("fs12")
for g in defs:
    q = Q.get(g); res = []
    t1 = []
    for k, p in (("psnr", 2), ("ssim", 3)):
        r = cmp(q and q[k], f12 and f12[k], "max", p); res.append(("표1", k, r)); t1.append(f"{q[k]:.{p}f} {r}" if q else "?")
    for m, ml in M:
        for k, kl, how, p in K:
            a = A[m].get(g); b = A[m].get("fs12")
            res.append((ml, kl, cmp(a and a.get(k), b and b.get(k), how, p)))
    w = sum(r == "W" for *_, r in res); l = sum(r == "L" for *_, r in res); e = sum(r == "=" for *_, r in res)
    lost = ", ".join(f"{a}:{b}" for a, b, r in res if r == "L")
    L.append(f"| {lab[g]} | {t1[0]} | {t1[1]} | {w} | {l} | {e} | {lost} |")
L += ["", f"FaceShield ε12 표1: PSNR {f12['psnr']:.2f} · SSIM {f12['ssim']:.3f}" if f12 else "", "",
      "### 모델별 ISM ↓ (소스 ↔ 보호본 합성, IR-SE50)", "",
      "| 모델 | 원본 | " + " | ".join(lab[g] for g in ["fs12"] + defs) + " |", "|---|" + "---:|" * (len(defs) + 2)]
for m, ml in M:
    c = A[m].get("clean"); row = [f"{c['ism']:.3f}" if c else "?"]
    for g in ["fs12"] + defs:
        a = A[m].get(g); row.append(f"{a['ism']:.3f}" if a else "?")
    L.append(f"| {ml} | " + " | ".join(row) + " |")
open(OUT, "w").write("\n".join(L) + "\n"); print("wrote", OUT)
