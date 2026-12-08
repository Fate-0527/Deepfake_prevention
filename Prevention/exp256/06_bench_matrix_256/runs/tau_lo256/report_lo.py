# -*- coding: utf-8 -*-
"""tau_lo256 보고서 (계획 v3 Task T4 Step 4). 판정 규칙 2·3 을 자동 적용해 후보를 표시하고, 가시성은 사용자 판정 칸으로 비워 둔다.

사용: python3 report_lo.py <g1.json> <g23.json> <출력.md>      (이미 있으면 거부)
판정 규칙(계획에 미리 정함): 후보 = 계열 평균 CIDR(IR-SE50)이 0.65/0.65 보다 0.03 이상 높은 칸.
  계열마다 최대 2칸 — 같은 조건을 넘는 칸 가운데 보호본 PSNR 이 높은(섭동이 작은) 순. 1장이라 채택은 하지 않는다.
"""
import os, sys, json, math

G1, G23, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
if os.path.exists(OUT): sys.exit(f"이미 있음(덮어쓰기 거부): {OUT}")
J1, J2 = json.load(open(G1)), json.load(open(G23))
R = "/data2/deepfake/exp256/runs/tau_lo256"
TV = [0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35]; TI = [0.65, 0.50, 0.35, 0.20, 0.05]
def tag(v, i): return f"V{round(v*100):03d}_I{round(i*100):03d}"
FAMILY = J1["models"]; MODELS = list(FAMILY); FAM = ["DiT", "GAN", "Diff"]
V = J1["vis"]; fam = J1["fam_cidr_irse"]
L = []
def w(s=""): L.append(s)
def f3(x): return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"

def table(title, fn, note=""):
    w(f"**{title}**" + (f" — {note}" if note else "")); w()
    w("| τ_vae \\ τ_id | " + " | ".join(f"{i:.2f}" for i in TI) + " |")
    w("|---|" + "---|" * len(TI))
    for v in TV:
        w(f"| **{v:.2f}** | " + " | ".join(fn(tag(v, i)) for i in TI) + " |")
    w()

def r1(m, c): return J1["res"].get(m, {}).get(c, {})
def r2(m, c): return J2["res"].get(m, {}).get(c, {})
def fam_mean(c, key, src):
    """계열별 평균과 개수. 검출 실패(None/NaN)는 빼고 개수로 드러낸다."""
    vals = {f: [] for f in FAM}
    for m in MODELS:
        x = src(m, c).get(key)
        if x is None or (isinstance(x, float) and math.isnan(x)): continue
        vals[FAMILY[m]].append(x)
    return {f: (sum(v) / len(v) if v else None) for f, v in vals.items()}, {f: len(v) for f, v in vals.items()}

w(f"# τ 경계 파일럿 (256, 1장 × 8모델) — 결과 보고  `{J1['sid']}`")
w()
w(f"채점 {J1['made']} (1군) · {J2['made']} (2·3군) · 계획 `results/PLAN_tau256_gan_diff.md` v3 0단계 · 실험 `runs/tau_lo256`")
w()
w("설정: 무계 C&W, eps 8(초기화 반경) · EOT k4/min0.25 · steps 800 · bsearch 10 · lr 0.003 · r50_only · seed 17730(=B_k4m25 의 이 장) · w 1/1. "
  "격자 τ_vae {0.65…0.35} × τ_id {0.65, 0.50, 0.35, 0.20, 0.05}. 0.65/0.65 는 eot_ablate B_k4m25 재사용.")
w()

w("지표 구성 (사용자 11-12 확정):"); w()
w("| 줄 | 지표 | 비교 대상 |"); w("|---|---|---|")
for row in ("| 0 | PSNR · SSIM · LPIPS · L2 | 소스 vs 보호본 |", "| 1 | ISM · CIDR (IR-SE50) | 소스 ↔ 보호본 합성 |",
            "| 2 | PSNR · SSIM | clean 합성 ↔ 보호본 합성 |", "| 3 | ArcFace · VGG-Face 코사인 | 소스 ↔ 보호본 합성 |"):
    w(row)
w()

# ── 1. 상태 ──
w("## 1. 실행 상태"); w()
n_att = sum(1 for v in TV for i in TI if tag(v, i) in V)
viol = [t for t, x in V.items() if x.get("viol", 0) > 0]
w(f"- 보호본 {n_att}/35칸, viol>0: {viol if viol else '없음'}")
miss = {}
for m in MODELS:
    conds = ["clean"] + (["clean_r2"] if m in ("diffswap", "diffface") else []) + J1["cells"]
    have = sum(1 for c in conds if os.path.exists(f"{R}/swaps/{m}/{c}/{J1['sid']}.png"))
    miss[m] = f"{have}/{len(conds)}"
w("- 스왑 출력: " + " · ".join(f"{m} {miss[m]}" for m in MODELS))
w("- 재현성(max/mean |Δ|, 0~255):")
for k, x in J2.get("reproducibility", {}).items():
    w(f"  - {k}: " + (f"max {x['max']}, mean {x['mean']:.2f}" if "max" in x else f"크기 다름 {x}"))
w()
w("착지값 (s_vae / s_id, bsearch 가 고른 c):"); w()
table("s_vae / s_id / c", lambda t: (f"{V[t]['s_vae']:.3f} / {V[t]['s_id']:.3f} / {V[t]['c']:.0f}" if t in V else "–"))

# ── 2. 원본 합성 유효성 ──
w("## 2. 원본 합성 유효성 (img00000025, FAR 0.1% 임계 IR-SE50 0.322 · ArcFace 0.238)"); w()
w("| 모델 | 계열 | cos(소스, clean) IR-SE50 | ArcFace | 유효 |"); w("|---|---|---|---|---|")
for m in MODELS:
    c = r1(m, "clean")
    w(f"| {m} | {FAMILY[m]} | {f3(c.get('irse_cos'))} | {f3(c.get('arc_cos'))} | "
      f"{'예' if c.get('valid_irse') and c.get('valid_arc') else '**아니오**' if c else '–'} |")
w()

# ── 3. 0줄: 보호본 화질 ──
Q0 = J2.get("prot_q", {})
w("## 3. 0줄 — 보호본 화질 (소스 vs 보호본) · 육안 판정은 사용자가 한다 (그리드 `grids/prot_{full,zoom,diff}.png`)"); w()
table("0줄 PSNR↑ / SSIM↑ / LPIPS↓ / L2↓", lambda t: (
      f"{Q0[t]['psnr']:.1f} / {Q0[t]['ssim']:.4f} / {Q0[t]['lpips']:.4f} / {Q0[t]['l2']:.2f}" if t in Q0 else "–"),
      "score_all 표 A·quality_confirm20 과 같은 정의(RGB [0,1], LPIPS alex, L2 = ‖δ‖₂)")
table("보조: L∞ / >8/255(%) / 피부|d|", lambda t: (f"{V[t]['Linf']:.0f} / {100*V[t]['gt8']:.2f} / {V[t]['skin_d']:.2f}" if t in V else "–"),
      ">8/255 1%는 보조 지표")
table("육안 판정 (사용자 기입: 안 보임 ○ / 보임 ×)", lambda t: " ")

# ── 4. 방어: 계열 CIDR + 후보 ──
w("## 4. 1줄 — 방어: CIDR·ISM (IR-SE50, 논문 정의, 소스 ↔ 보호본 합성) — 그리드 `grids/swap_<모델>.png`·`metrics_family.png`"); w()
cand = {}
for f in FAM:
    base = (fam.get("V065_I065") or {}).get(f)
    table(f"{f} 계열 평균 CIDR", lambda t, f=f, base=base: (
        "–" if (fam.get(t) or {}).get(f) is None else
        (f"**{fam[t][f]:.3f}**" if base is not None and fam[t][f] >= base + 0.03 else f"{fam[t][f]:.3f}")),
        f"기준 0.65/0.65 = {f3(base)}, 굵게 = 기준 +0.03 이상")
    if base is not None:
        q = [t for t in fam if t != "V065_I065" and (fam[t] or {}).get(f) is not None and fam[t][f] >= base + 0.03 and t in V]
        q.sort(key=lambda t: -V[t]["PSNR"])
        cand[f] = q
w("**자동 후보 (규칙 3: 기준 +0.03 이상, 계열마다 PSNR 높은 순 최대 2칸 — 가시성은 사용자 판정으로 거른다)**"); w()
for f in FAM:
    q = cand.get(f, [])
    w(f"- {f}: " + (", ".join(f"{t}(CIDR {fam[t][f]:.3f}, PSNR {V[t]['PSNR']:.1f})" for t in q[:2])
                   + (f" … 조건 충족 {len(q)}칸" if len(q) > 2 else "") if q else "없음 → 0.65/0.65 유지"))
w()
for m in MODELS:
    table(f"{m} ({FAMILY[m]}) CIDR / ISM", lambda t, m=m: (
        f"{r1(m,t)['cidr_irse']:.3f} / {r1(m,t)['ism_irse']:.3f}" if "cidr_irse" in r1(m, t) else "–"))

# ── 5. 2·3군 (계열 평균) ──
w("## 5. 2줄 (clean 합성 ↔ 보호본 합성 PSNR·SSIM) · 3줄 (소스 ↔ 보호본 합성 ArcFace·VGG-Face 코사인)"); w()
for key, lab in (("psnr", "2줄 PSNR ↓"), ("ssim", "2줄 SSIM ↓"), ("arc_sp", "3줄 ArcFace cos(소스, 보호본 합성) ↓"),
                 ("vgg_sp", "3줄 VGG-Face cos(소스, 보호본 합성) ↓")):
    for f in FAM:
        def cell(t, f=f, key=key):
            mm, nn = fam_mean(t, key, r2)
            return "–" if mm[f] is None else f"{mm[f]:.3f}" + ("" if nn[f] == sum(1 for m in MODELS if FAMILY[m] == f) else f" (n={nn[f]})")
        table(f"{lab} — {f} 평균", cell)
w("검출 실패 칸은 평균에서 빠지고 n 을 표시한다(0으로 메우지 않음). 모델별 값은 아래 표와 `*_perimage.csv`.")
w()
w("### 모델별 2줄·3줄 (칸 = 2 PSNR / SSIM ‖ 3 ArcF / VGGF, 3줄은 소스 기준)"); w()
def cell23(m, t):
    b = r2(m, t)
    if "psnr" not in b: return "–"
    arc = "검출 실패" if b.get("arc_sp") is None else f"{b['arc_sp']:.3f} / {f3(b.get('vgg_sp'))}"
    return f"{b['psnr']:.1f} / {b['ssim']:.3f} ‖ {arc}"
for m in MODELS:
    table(f"{m} ({FAMILY[m]})", lambda t, m=m: cell23(m, t))

# ── 6. 해석 주의 ──
w("## 6. 해석 주의 (계획서 그대로)"); w()
for s in ["1장이다. 방향과 후보만 본다. 경계의 절대 위치는 장마다 다르다(tau_deep_256 5장에서 >8/255 1% 선이 img02 는 0.50 전, img38 은 0.35 근처).",
          "img00000025 는 τ 튜닝 풀 이미지다. 헤드라인은 2단계 200장(+ test150)으로 낸다.",
          "0단계 DiffSwap 은 1쌍 구성(z_src = 자기 타깃)이라 A2·본실험의 DiffSwap 값과 비교하지 않는다. DiffFace 도 1쌍 실행이라 A2 clean 과 잡음 위치가 다르다.",
          "DiffSwap 은 원본 합성부터 약하다(정본 200장 중 138장이 임계 미달). 이 장은 통과하지만 경계(.40/.34)다.",
          "무계라 섭동량이 비교군보다 크다. 깊은 칸은 더 크다. 예산을 맞춘 비교라고 쓰지 않는다.",
          "DiT 스왑은 이번에 새로 만든 것이다. tau_deep_256 의 DiT 결론(다른 스왑 엔진 출력)과 섞지 않는다.",
          "ArcFace 는 CPU ORT 로 쟀다. GPU 산출(paper_cidr 등)과 장별 |차| 중앙 4.4e-4·최대 1.5e-3(편향 없음) — 칸끼리 비교에는 영향 없다.",
          "\"0.65 는 격자 모서리이니 더 내리면 계속 오른다\"는 예측은 11-03 에 한 번 틀렸다. 이 표가 그 예측을 잰다."]:
    w(f"- {s}")
w()
w("다음: 사용자가 3절 가시성과 4절 후보를 보고 후보 τ 를 고르면 T5(confirm20 20장 × 8모델 확인)로 간다. 본실험은 승인 뒤.")
open(OUT, "w").write("\n".join(L) + "\n")
print("->", OUT)
