# -*- coding: utf-8 -*-
"""ISM · CIDR 채점 — ICML 2026 (Baek et al.) CIDR 정의를 그대로 따른다.

  CIDR = mean_i max(0, 1 − L_ID(x_i, G(x_i)) / L_ID(x_i, G(x_adv,i)))    논문 식 (2) + 각주 1 (0 클리핑)
  L_ID = 1 − cos  (IR-SE50, 고정 크롭)
  ISM  = mean_i cos(x_i, G(x_adv,i)) = 1 − mean_i L_ID(x_i, G(x_adv,i))   같은 IR-SE50

  L_ID 는 pdbench evaluation/evaluate_id.py 의 load_image_as_tensor · compute_id_loss 를
  그대로 import 해서 부른다(옮겨 적지 않음). 장별 클리핑 식도 evaluate_id.py:157 과 같다.
  필터 없음 — 정본 200장 전부. 모든 모델이 같은 200장이라 모델 평균도 같은 집합의 평균이다.

교차검증 (MAIN_SETUP §7 · CHECKLIST D1 "평가 인코더 2종을 항상 함께 본다"):
  ArcFace antelopev2 (det 320, thresh 0.05, 최대 얼굴) 로 같은 장별 식의 ISM/CIDR 을 낸다.
  얼굴 검출 실패 장은 그 칸에서만 빠지고 n 을 병기한다.

체크포인트: pdbench 가 기대하는 deepfake_generators/face_idloss/model_ir_se50.pth 는 디스크에 없다.
  디스크의 model_ir_se50.pth 사본 4개는 md5 가 모두 같다(pSp 표준 IR-SE50). REFace 사본을 쓴다.

사용:  score_paper_cidr.py <출력 접두어> [모델1,모델2,...]
  출력  <접두어>.md / .json / _perimage.csv   — 이미 있으면 거부한다(CHECKLIST D2).
  모델 칸(clean 포함)이 200장을 다 갖추지 않으면 그 칸은 채점하지 않고 '미완 k/200' 으로 적는다.
"""
import os, sys, csv, json, math, time, hashlib
import numpy as np, cv2, torch

E = "/data2/deepfake/exp256"
PDB = "/data2/deepfake/DeepFake_Prevention/Prevention/pdbench"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
CKPT = "/data2/deepfake/DeepFake_Prevention/Prevention/REFace/Other_dependencies/arcface/model_ir_se50.pth"
CKPT_MD5 = "ccee24aae1d3"          # 디스크 사본 4개 공통 md5 앞자리
PAIRS = f"{E}/csv/clean_celeba.csv"

# 모델 → 스왑 경로 틀 ({c}=조건, {i}=pair id). 표 열 순서 = 이 순서.
SWAP = {
    "simswap":   f"{E}/runs/a1_256gan/swaps/simswap/{{c}}/{{i}}.png",
    "blendswap": f"{E}/runs/a1_256gan/swaps/blendswap/{{c}}/{{i}}.png",
    "instantid": f"{E}/runs/a1_256gan/swaps/instantid/{{c}}/{{i}}.png",
    "qwen2509":  f"{E}/swaps/celeba/{{c}}/qwen2509/{{i}}.png",
    "qwen2511":  f"{E}/swaps/celeba/{{c}}/qwen2511/{{i}}.png",
    "klein4b":   f"{E}/swaps/celeba/{{c}}/klein4b/{{i}}.png",
    "klein9b":   f"{E}/swaps/celeba/{{c}}/klein9b/{{i}}.png",
}
METH = [("dfrap", "DF-RAP"), ("fs8", "FaceShield ε=8"), ("fs12", "FaceShield ε=12"),
        ("init", "Initiative"), ("anti", "Anti-Forgery"),
        ("o200e8", "Ours CW-8 (200st)"), ("o800e8", "Ours CW-8 (800st)"), ("o800e12", "Ours CW-12 (800st)")]

if len(sys.argv) < 2:
    sys.exit(__doc__)
PREFIX = sys.argv[1]
MODELS = sys.argv[2].split(",") if len(sys.argv) > 2 else list(SWAP)
for m in MODELS:
    if m not in SWAP: sys.exit(f"알 수 없는 모델: {m}")
OUTS = [f"{PREFIX}.md", f"{PREFIX}.json", f"{PREFIX}_perimage.csv"]
for o in OUTS:
    if os.path.exists(o): sys.exit(f"출력이 이미 있음(덮어쓰기 거부, CHECKLIST D2): {o}")

h = hashlib.md5(open(CKPT, "rb").read()).hexdigest()
if not h.startswith(CKPT_MD5): sys.exit(f"IR-SE50 체크포인트 md5 불일치: {h}")

# ── 논문 지표 코드 (pdbench) ────────────────────────────────────────────────
sys.path.insert(0, PDB)
from evaluation import evaluate_id as EI
from evaluation.face_idloss import IDLoss
EI.arcface = IDLoss(CKPT).to(EI.DEVICE).eval()     # _arcface() 가 이 객체를 쓴다

# ── 교차검증 인코더 ──────────────────────────────────────────────────────────
from insightface.app import FaceAnalysis
import onnxruntime as ort, insightface
app = FaceAnalysis(name="antelopev2", root=IR,
                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=0, det_size=(320, 320)); app.det_model.det_thresh = 0.05
_arc = {}
def arc_emb(p):
    if p not in _arc:
        v = None; f = app.get(cv2.imread(p))
        if f:
            b = max(f, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            v = b.embedding / np.linalg.norm(b.embedding)
        _arc[p] = v
    return _arc[p]

ids = [r[0] for r in list(csv.reader(open(PAIRS)))[1:]]
src = {i: f"{E}/src256/celeba/{i}.png" for i in ids}
_src_t = {}
def src_t(i):
    if i not in _src_t: _src_t[i] = EI.load_image_as_tensor(src[i])
    return _src_t[i]

def have(m, c): return sum(os.path.exists(SWAP[m].format(c=c, i=i)) for i in ids)

t0 = time.time()
rows = []                      # 장별: model, cond, id, irse_loss, arc_cos
res = {}                       # res[m][cond] = {...}
for m in MODELS:
    res[m] = {}
    nc = have(m, "clean")
    if nc < len(ids):
        res[m]["_status"] = f"clean 미완 {nc}/{len(ids)}"; print(f"[{m}] {res[m]['_status']} — 건너뜀", flush=True)
        continue
    Lc, Ac = {}, {}
    for i in ids:
        p = SWAP[m].format(c="clean", i=i)
        Lc[i] = EI.compute_id_loss(src_t(i), EI.load_image_as_tensor(p))
        a, b = arc_emb(src[i]), arc_emb(p)
        Ac[i] = float(a @ b) if (a is not None and b is not None) else float("nan")
        rows.append((m, "clean", i, Lc[i], Ac[i]))
    res[m]["clean"] = {"n": len(ids), "ism_irse": float(np.mean([1 - Lc[i] for i in ids])),
                       "ism_arc": float(np.nanmean([Ac[i] for i in ids])),
                       "n_arc": int(sum(not math.isnan(Ac[i]) for i in ids))}
    for g, lab in METH:
        k = have(m, g)
        if k < len(ids):
            res[m][g] = {"status": f"미완 {k}/{len(ids)}"}; continue
        Lp, Ap, cid_i, cid_a = [], [], [], []
        for i in ids:
            p = SWAP[m].format(c=g, i=i)
            lp = EI.compute_id_loss(src_t(i), EI.load_image_as_tensor(p))
            org_id, adv_id = Lc[i], lp
            relative_id = max(0, 1 - org_id / adv_id) if adv_id != 0 else 0     # evaluate_id.py:157
            Lp.append(lp); cid_i.append(relative_id)
            a, b = arc_emb(src[i]), arc_emb(p)
            ap = float(a @ b) if (a is not None and b is not None) else float("nan")
            rows.append((m, g, i, lp, ap))
            if not (math.isnan(ap) or math.isnan(Ac[i])):
                Ap.append(ap); cid_a.append(max(0, 1 - (1 - Ac[i]) / (1 - ap)) if ap != 1 else 0)
        res[m][g] = {"n": len(Lp), "ism_irse": float(1 - np.mean(Lp)), "cidr_irse": float(np.mean(cid_i)),
                     "n_arc": len(Ap), "ism_arc": float(np.mean(Ap)), "cidr_arc": float(np.mean(cid_a))}
    print(f"[{time.time()-t0:6.0f}s] {m} 완료", flush=True)

# ── 보호본 품질 (원본 소스 ↔ 보호본) ─────────────────────────────────────────
qual = {}
for g, lab in METH:
    v = []
    for i in ids:
        b = f"{E}/prot/celeba/{g}/{i}.png"
        if not os.path.exists(b): continue
        A = cv2.imread(src[i]).astype(float); B = cv2.imread(b).astype(float)
        d = B - A; mse = (d ** 2).mean()
        v.append((10 * math.log10(255 ** 2 / max(mse, 1e-12)), float(np.abs(d).max())))
    qual[g] = {"n": len(v), "psnr": float(np.mean([x[0] for x in v])), "linf": float(np.max([x[1] for x in v]))} if v else None

# ── 보고서 ──────────────────────────────────────────────────────────────────
L = []
def s(x=""): L.append(x)
done = [m for m in MODELS if "clean" in res[m]]
full = [m for m in done if all("n" in res[m].get(g, {}) for g, _ in METH)]   # 평균에 넣는 모델

def matrix(title, key, clean_key=None, better="↑"):
    s(f"## {title}")
    s(f"  {'기법':20s} {'L∞':>4s}" + "".join(f"{m:>11s}" for m in MODELS) + f"{'평균':>9s}")
    if clean_key:
        s(f"  {'(clean, 보호 없음)':20s} {'':>4s}" + "".join(
            f"{res[m]['clean'][clean_key]:11.4f}" if m in done else f"{'—':>11s}" for m in MODELS)
          + (f"{np.mean([res[m]['clean'][clean_key] for m in full]):9.4f}" if full else ""))
    for g, lab in METH:
        cells = []
        for m in MODELS:
            r = res[m].get(g, {})
            cells.append(f"{r[key]:11.4f}" if key in r else f"{('미완' if 'status' in r else '—'):>11s}")
        avg = f"{np.mean([res[m][g][key] for m in full]):9.4f}" if full else ""
        lq = f"{qual[g]['linf']:4.0f}" if qual.get(g) else f"{'':>4s}"
        s(f"  {lab:20s} {lq}" + "".join(cells) + avg)
    s()

s("```")
s("256 · 정본 200장 — ISM / CIDR (ICML 2026 Baek et al. 정의 그대로)")
s("=" * 100)
s(f"세트: csv/clean_celeba.csv (CelebA-HQ 앞200 ↔ 뒤200 역순 1:1), n={len(ids)}, 필터 없음")
s("CIDR = mean_i max(0, 1 − L_ID(x,G(x)) / L_ID(x,G(x_adv)))   L_ID = 1 − cos")
s("ISM  = mean_i cos(x, G(x_adv))                                 낮을수록 방어 성공")
s("주 인코더: IR-SE50 고정크롭 — pdbench evaluate_id.py 의 load_image_as_tensor·compute_id_loss 직접 호출")
s(f"          체크포인트 {CKPT} (md5 {h[:12]})")
s("교차검증: ArcFace antelopev2 (det 320, thresh 0.05) — 같은 장별 식")
s(f"환경: torch {torch.__version__} · insightface {insightface.__version__} · onnxruntime {ort.__version__} · "
  f"{os.path.basename(os.path.dirname(os.path.dirname(sys.executable)))} env")
s(f"모델 평균 열 = 모든 기법이 200장을 갖춘 모델만: {', '.join(full) if full else '없음'}")
for m in MODELS:
    if "_status" in res[m]: s(f"  · {m}: {res[m]['_status']}")
s()
s("## 보호본 품질 (원본 소스 ↔ 보호본)")
s(f"  {'기법':20s} {'PSNR↑':>7s} {'L∞↓':>5s}")
for g, lab in METH:
    if qual.get(g): s(f"  {lab:20s} {qual[g]['psnr']:7.2f} {qual[g]['linf']:5.0f}")
s()
matrix("CIDR ↑  [주 지표 · IR-SE50 · 논문 정의]", "cidr_irse")
matrix("ISM ↓  [IR-SE50]", "ism_irse", clean_key="ism_irse")
matrix("CIDR ↑  [교차검증 · ArcFace antelopev2]", "cidr_arc")
matrix("ISM ↓  [교차검증 · ArcFace antelopev2]", "ism_arc", clean_key="ism_arc")
na = [(m, g, res[m][g]["n_arc"]) for m in done for g, _ in METH if "n_arc" in res[m].get(g, {}) and res[m][g]["n_arc"] < len(ids)]
s("ArcFace 검출 실패로 n<200 인 칸: " + (", ".join(f"{m}/{g} {n}" for m, g, n in na) if na else "없음"))
s(f"\n총 소요 {time.time()-t0:.0f}초")
s("```")

open(OUTS[0], "w").write("\n".join(L) + "\n")
json.dump({"models": MODELS, "avg_models": full, "res": res, "qual": qual,
           "ckpt_md5": h, "n": len(ids)}, open(OUTS[1], "w"), ensure_ascii=False, indent=1)
with open(OUTS[2], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "cond", "id", "irse_loss", "arc_cos"]); w.writerows(rows)
print("\n".join(L)); print(f"-> {OUTS[0]}", flush=True)
