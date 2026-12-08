# -*- coding: utf-8 -*-
"""tau_lo256 육안 판정 그리드 (계획 v3 Task T4 Step 3) — 사용자 지표 구성(11-12 확정)을 칸마다 싣는다.

사용: PYTHONNOUSERSITE=1 /data2/cache/pipeline/envs/frscore/bin/python -I make_lo_grid.py <g1.json> <출력폴더> [<g23.json>]
  g23.json 을 안 주면 g1 경로의 '_g1.json' 을 '_g23.json' 으로 바꿔 찾는다(final_chain2.sh 의 호출 그대로 쓰기 위해).

사용자 지표 구성 (줄 번호를 칸 글자 앞에 붙인다)
  0  PSNR · SSIM · LPIPS · L2      소스 vs 보호본               (score_lo_g23 prot_q)
  1  ISM · CIDR (IR-SE50)          소스 ↔ 보호본 합성            (score_lo_g1)
  2  PSNR · SSIM                   clean 합성 ↔ 보호본 합성       (score_lo_g23 psnr·ssim)
  3  ArcFace · VGG-Face 코사인      소스 ↔ 보호본 합성            (score_lo_g23 arc_sp·vgg_sp)

  prot_full / prot_zoom(중앙 96px ×3) / prot_diff(|δ|×10) — 7×5 (행 τ_vae, 열 τ_id) + 원본. 칸 글자 = 0줄 + 보조(L∞·>8/255·피부|d|, 흐리게)
  swap_<모델>.png (8장) — 소스·타깃·clean 합성 + 7×5 보호본 합성. 칸 글자 = 0~3줄
  metrics_family.png — 0줄(모델 무관) 7×5 + 계열(DiT·GAN·Diff) × 1~3줄 지표 평균 7×5. 칸 색: 유리한 쪽일수록 초록
  cidr_family.png — 계열 평균 CIDR(IR-SE50) 7×5, 0.65/0.65 대비 +0.03 이상은 초록 (판정 규칙 3)
출력 파일이 이미 있으면 거부한다.
"""
import os, sys, json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"; R = f"{E}/runs/tau_lo256"; SID = "img00000025"
G1, OUTD = sys.argv[1], sys.argv[2]
G23 = sys.argv[3] if len(sys.argv) > 3 else G1.replace("_g1.json", "_g23.json")
J = json.load(open(G1))
J2 = json.load(open(G23)) if (G23 != G1 and os.path.exists(G23)) else {"res": {}, "prot_q": {}}
if not J2["res"]: print(f"[경고] 2·3군 json 없음({G23}) — 0·2·3줄 없이 그린다", flush=True)
Q0 = J2.get("prot_q", {})
TV = [0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35]; TI = [0.65, 0.50, 0.35, 0.20, 0.05]
def tag(v, i): return f"V{round(v*100):03d}_I{round(i*100):03d}"
SRC = f"{E}/src256/celeba/{SID}.png"
TGT = open(f"{R}/pair1.csv").read().strip().split("\n")[1].split(",")[2]
MODELS = list(J["models"]); FAMILY = J["models"]; FAM = ["DiT", "GAN", "Diff"]
os.makedirs(OUTD, exist_ok=True)
names = ([f"prot_{m}.png" for m in ("full", "zoom", "diff")] + [f"swap_{m}.png" for m in MODELS]
         + ["metrics_family.png", "cidr_family.png"])
for n in names:
    if os.path.exists(f"{OUTD}/{n}"): sys.exit(f"이미 있음(덮어쓰기 거부): {OUTD}/{n}")

def font(sz):
    for p, i in (("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1),
                 ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0)):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz, index=i)
            except Exception: pass
    return ImageFont.load_default()
f1, f2, f3 = font(24), font(15), font(19)
CW, PAD, LH, RLAB, HDR = 256, 12, 19, 150, 100
CROP, ZOOM, AMP = 96, 3, 10
WHITE, DIM, DIMMER, GREEN, RED, L0 = (180, 190, 210), (150, 160, 185), (120, 128, 150), (120, 230, 150), (200, 90, 90), (215, 200, 150)
LEGEND = ["0 PSNR·SSIM·LPIPS·L2 : 소스 vs 보호본          1 ISM↓·CIDR↑ (IR-SE50) : 소스 ↔ 보호본 합성",
          "2 PSNR↓·SSIM↓ : clean 합성 ↔ 보호본 합성       3 ArcFace↓·VGG-Face↓ 코사인 : 소스 ↔ 보호본 합성      노란 테두리 = 0.65/0.65 기준"]

def load(p, size=None):
    im = Image.open(p).convert("RGB")
    if size and im.size != (size, size): im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32)
def num(x, fmt):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)
def line0(t):
    q = Q0.get(t)
    if not q: return [("0 없음", RED), ("", WHITE)]
    return [(f"0 PSNR {q['psnr']:.1f}  SSIM {q['ssim']:.4f}", L0), (f"0 LPIPS {q['lpips']:.4f}  L2 {q['l2']:.2f}", L0)]

def grid(title, legend, ntext, cell_fn, lead):
    """lead = [(라벨|라벨목록, 배열)] 왼쪽 고정 열(첫 행에만). cell_fn(tag) -> (배열|None, [(글자, 색)])"""
    W = RLAB + (len(TI) + len(lead)) * (CW + PAD) + PAD
    rh = ntext * LH + 6 + CW + PAD
    cv = Image.new("RGB", (W, HDR + len(TV) * rh + PAD), (22, 22, 26)); dr = ImageDraw.Draw(cv)
    dr.text((8, 8), title, font=f1, fill=(255, 220, 120))
    for k, s in enumerate(legend): dr.text((8, 40 + k * LH), s, font=f2, fill=DIM)
    x0 = RLAB + len(lead) * (CW + PAD)
    for j, i in enumerate(TI):
        dr.text((x0 + j * (CW + PAD), HDR - 28), f"τ_id {i:.2f}", font=f3, fill=(255, 255, 255))
    for r, v in enumerate(TV):
        ry = HDR + r * rh; iy = ry + ntext * LH + 6
        dr.text((8, iy + CW // 2 - 12), f"τ_vae {v:.2f}", font=f3, fill=(200, 205, 225))
        if r == 0:
            for k, (lab, a) in enumerate(lead):
                x = RLAB + k * (CW + PAD)
                for q, s in enumerate(lab if isinstance(lab, list) else [lab]):
                    dr.text((x, ry + q * LH), s, font=f2, fill=WHITE)
                cv.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (x, iy))
        for j, i in enumerate(TI):
            a, txt = cell_fn(tag(v, i))
            x = x0 + j * (CW + PAD)
            for k, (t, col) in enumerate(txt): dr.text((x, ry + k * LH), t, font=f2, fill=col)
            if a is not None: cv.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (x, iy))
            if tag(v, i) == "V065_I065":
                dr.rectangle([x - 3, iy - 3, x + CW + 2, iy + CW + 2], outline=(255, 200, 60), width=3)
    return cv

# ── 보호본: 0줄 + 보조 가시성 ──────────────────────────────────────────────
orig = load(SRC)
def view(a, mode):
    if mode == "full": return a
    y0 = x0 = (256 - CROP) // 2
    if mode == "zoom":
        return np.asarray(Image.fromarray(a[y0:y0+CROP, x0:x0+CROP].astype(np.uint8)).resize((CW, CW), Image.NEAREST), np.float32)
    return np.asarray(Image.fromarray(np.clip(np.abs(a - orig) * AMP, 0, 255).astype(np.uint8)).resize((CW, CW), Image.NEAREST), np.float32)

for mode, lab in (("full", "전체"), ("zoom", f"확대 ×{ZOOM} (중앙 {CROP}px)"), ("diff", f"차분 |δ|×{AMP}")):
    def cell(t, mode=mode):
        p = f"{R}/out/main/{t}/{SID}.png"
        if not os.path.exists(p): return None, [("없음", RED)]
        V = J["vis"].get(t, {})
        return view(load(p), mode), line0(t) + [
            (f"L∞ {num(V.get('Linf'), '.0f')}  >8 {num(100*V['gt8'] if 'gt8' in V else None, '.2f')}%  피부 {num(V.get('skin_d'), '.2f')}", DIMMER)]
    grid(f"[보호본 · {lab}] {SID}",
         ["0 PSNR↑·SSIM↑·LPIPS↓·L2↓ : 소스 vs 보호본      (흐린 줄 = 보조: L∞, 8/255 넘는 채널 비율, 평탄·중간톤 화소의 평균 |δ|)",
          "노란 테두리 = 0.65/0.65 기준"],
         3, cell, [("원본", view(orig, mode))]).save(f"{OUTD}/prot_{mode}.png")

# ── 합성: 0~3줄 ────────────────────────────────────────────────────────────
def r1(m, t): return J["res"].get(m, {}).get(t, {})
def r2(m, t): return J2["res"].get(m, {}).get(t, {})
for m in MODELS:
    def cell(t, m=m):
        p = f"{R}/swaps/{m}/{t}/{SID}.png"
        if not os.path.exists(p): return None, line0(t) + [("합성 없음", RED)]
        a, b = r1(m, t), r2(m, t)
        txt = line0(t)
        txt.append((f"1 ISM {a['ism_irse']:.3f}  CIDR {a['cidr_irse']:.3f}", GREEN if a["cidr_irse"] >= 0.1 else WHITE)
                   if "cidr_irse" in a else ("1 채점 없음", RED))
        if "psnr" in b:
            txt.append((f"2 PSNR {b['psnr']:.1f}  SSIM {b['ssim']:.3f}" + ("  (축소)" if b.get("resized") else ""), WHITE))
            txt.append(("3 소스/합성 얼굴 검출 실패" if b.get("arc_sp") is None else
                        f"3 ArcF {b['arc_sp']:.3f}  VGGF {num(b.get('vgg_sp'), '.3f')}", WHITE))
        else:
            txt += [("2 없음", RED), ("3 없음", RED)]
        return load(p, CW), txt
    cl1, cl2 = r1(m, "clean"), r2(m, "clean")
    lead = [("소스", load(SRC, CW)), ("타깃", load(TGT, CW))]
    pc = f"{R}/swaps/{m}/clean/{SID}.png"
    if os.path.exists(pc):
        lead.append((["clean 합성 (보호 없음)", f"1 ISM {num(cl1.get('irse_cos'), '.3f')}",
                      f"3 ArcF {num(cl2.get('arc_sp'), '.3f')}  VGGF {num(cl2.get('vgg_sp'), '.3f')}"], load(pc, CW)))
    grid(f"[{m} · {FAMILY[m]}] 보호본 합성", LEGEND, 5, cell, lead).save(f"{OUTD}/swap_{m}.png")

# ── 요약: 0줄(모델 무관) + 계열 × 1~3줄 ────────────────────────────────────
MET0 = [("0 PSNR", "psnr", +1, ".1f"), ("0 SSIM", "ssim", +1, ".4f"), ("0 LPIPS", "lpips", -1, ".4f"), ("0 L2", "l2", -1, ".2f")]
METF = [("1 ISM", lambda m, t: r1(m, t).get("ism_irse"), -1, ".3f"), ("1 CIDR", lambda m, t: r1(m, t).get("cidr_irse"), +1, ".3f"),
        ("2 PSNR", lambda m, t: r2(m, t).get("psnr"), -1, ".1f"), ("2 SSIM", lambda m, t: r2(m, t).get("ssim"), -1, ".3f"),
        ("3 ArcF", lambda m, t: r2(m, t).get("arc_sp"), -1, ".3f"), ("3 VGGF", lambda m, t: r2(m, t).get("vgg_sp"), -1, ".3f")]
def fam_val(f, getter, t):
    ms = [m for m in MODELS if FAMILY[m] == f]
    v = [getter(m, t) for m in ms]; v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return (float(np.mean(v)) if v else None), len(v), len(ms)
cw, ch, lw, gap = 74, 26, 82, 24
bw = lw + len(TI) * cw; SEC = 40 + len(TV) * ch + 40
W = 150 + len(METF) * (bw + gap); H = 100 + (1 + len(FAM)) * SEC + 20
cv = Image.new("RGB", (W, H), (22, 22, 26)); dr = ImageDraw.Draw(cv)
dr.text((10, 8), f"지표 요약 — {SID} (1장)   0줄은 모델 무관, 1~3줄은 계열 평균", font=f3, fill=(255, 220, 120))
dr.text((10, 36), LEGEND[0] + "      " + LEGEND[1].split("      노란")[0], font=f2, fill=DIM)
dr.text((10, 56), "칸 색: 유리한 쪽일수록 초록 (0줄은 화질이 좋은 쪽, 1~3줄은 방어가 센 쪽: CIDR↑, 나머지↓).  * = 계열 모델 일부만(검출 실패·미완)",
        font=f2, fill=DIM)
def mini(bx, by, title, vals, sgn, fmt):
    xs = [x[0] for x in vals.values() if x[0] is not None]
    lo, hi = (min(xs), max(xs)) if xs else (0, 1)
    dr.text((bx + lw, by), f"{title} {'↑' if sgn > 0 else '↓'}", font=f3, fill=(255, 255, 255))
    dr.text((bx, by + 4), f"기준 {num(vals['V065_I065'][0], fmt)}", font=f2, fill=DIM)
    for j, i in enumerate(TI): dr.text((bx + lw + j * cw, by + 22), f"{i:.2f}", font=f2, fill=(200, 205, 225))
    for r, v in enumerate(TV):
        y = by + 42 + r * ch
        dr.text((bx, y), f"vae {v:.2f}", font=f2, fill=(200, 205, 225))
        for j, i in enumerate(TI):
            x, n, nm = vals[tag(v, i)]
            if x is None: dr.text((bx + lw + j * cw, y), "–", font=f2, fill=DIMMER); continue
            q = 0.5 if hi == lo else (x - lo) / (hi - lo)
            q = q if sgn > 0 else 1 - q
            col = tuple(int(c0 + (c1 - c0) * q) for c0, c1 in zip((150, 155, 170), (110, 235, 140)))
            dr.text((bx + lw + j * cw, y), format(x, fmt) + ("*" if n < nm else ""), font=f2, fill=col)
by = 90
dr.text((10, by + SEC // 2 - 24), "보호본", font=f1, fill=(255, 255, 255))
for a, (mn, key, sgn, fmt) in enumerate(MET0):
    mini(150 + a * (bw + gap), by, mn, {tag(v, i): ((Q0.get(tag(v, i)) or {}).get(key), 1, 1) for v in TV for i in TI}, sgn, fmt)
for k, f in enumerate(FAM):
    by = 90 + (k + 1) * SEC
    dr.text((10, by + SEC // 2 - 24), f, font=f1, fill=(255, 255, 255))
    for a, (mn, g, sgn, fmt) in enumerate(METF):
        mini(150 + a * (bw + gap), by, mn, {tag(v, i): fam_val(f, g, tag(v, i)) for v in TV for i in TI}, sgn, fmt)
cv.save(f"{OUTD}/metrics_family.png")

# ── 계열 CIDR 표 (판정 규칙 3) ─────────────────────────────────────────────
fam = J["fam_cidr_irse"]
cw, ch, lw = 92, 34, 110
W = 20 + len(FAM) * (lw + len(TI) * cw + 30); H = 90 + len(TV) * ch + 20
cv = Image.new("RGB", (W, H), (22, 22, 26)); dr = ImageDraw.Draw(cv)
dr.text((10, 8), f"계열 평균 CIDR (IR-SE50) — {SID}, 초록 = 0.65/0.65 대비 +0.03 이상", font=f3, fill=(255, 220, 120))
for k, f in enumerate(FAM):
    bx = 20 + k * (lw + len(TI) * cw + 30)
    base = (fam.get("V065_I065") or {}).get(f)
    dr.text((bx, 40), f"{f}  (기준 {base:.3f})" if base is not None else f"{f}  (기준 없음)", font=f3, fill=(255, 255, 255))
    for j, i in enumerate(TI): dr.text((bx + lw + j * cw, 64), f"id {i:.2f}", font=f2, fill=(200, 205, 225))
    for r, v in enumerate(TV):
        y = 90 + r * ch
        dr.text((bx, y), f"vae {v:.2f}", font=f2, fill=(200, 205, 225))
        for j, i in enumerate(TI):
            x = (fam.get(tag(v, i)) or {}).get(f)
            col = GREEN if (x is not None and base is not None and x >= base + 0.03) else WHITE
            dr.text((bx + lw + j * cw, y), "–" if x is None else f"{x:.3f}", font=f3, fill=col)
cv.save(f"{OUTD}/cidr_family.png")
print("->", OUTD, names)
