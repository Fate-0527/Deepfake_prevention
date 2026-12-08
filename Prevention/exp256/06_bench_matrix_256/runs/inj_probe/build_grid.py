# -*- coding: utf-8 -*-
"""inj_probe 15칸을 정본 5열 그리드 한 장으로 — 렌더는 tools/make_grid5.py 가 한다.

칸이 두 런(tau_deep_256 / tau_id_070)에 흩어져 있어 칸별 override 로 묶는다.
(4) 원본 합성도 각 행이 속한 런의 clean 을 쓴다(런마다 스왑 시드가 다를 수 있음).
행 라벨 = τ 값 · s_id(공격) · ΔDiT(프로브 rel‖Δv‖) · ISM clean→prot · CIDR(이 1장)
"""
import json, os, subprocess, sys
import numpy as np, cv2
from insightface.app import FaceAnalysis

E = "/data2/deepfake/exp256"
R = f"{E}/runs/inj_probe"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
ID = "img00000002"
PY = "/data2/cache/pipeline/envs/frscore/bin/python"

# tag -> (run, cond, τ라벨, prot경로템플릿 or None=기본)
TD = f"{E}/runs/tau_deep_256"; TI = f"{E}/runs/tau_id_070"
CELLS = [
    ("TD_T065",       TD, "T065",       "0.65/0.65", f"{E}/runs/eot_ablate/out/main/B_k4m25/{{id}}.png"),
    ("TD_A_V50",      TD, "A_V50",      "0.50/0.65", None),
    ("TD_B_V35",      TD, "B_V35",      "0.35/0.65", None),
    ("TD_C_V20",      TD, "C_V20",      "0.20/0.65", None),
    ("TD_D_I35",      TD, "D_I35",      "0.65/0.35", None),
    ("TD_E_V35I35",   TD, "E_V35I35",   "0.35/0.35", None),
    ("TD_F_V20I20",   TD, "F_V20I20",   "0.20/0.20", None),
    ("TI_V065_I065",  TI, "V065_I065",  "0.65/0.65", None),
    ("TI_V070_I070",  TI, "V070_I070",  "0.70/0.70", None),
    ("TI_V070_I050",  TI, "V070_I050",  "0.70/0.50", None),
    ("TI_V070_I035",  TI, "V070_I035",  "0.70/0.35", None),
    ("TI_V070_I020",  TI, "V070_I020",  "0.70/0.20", None),
    ("TI_V070_I000",  TI, "V070_I000",  "0.70/0.00", None),
    ("TI_V070_Im020", TI, "V070_Im020", "0.70/-0.20", None),
]
av = sys.argv[1:]
def _opt(name, dflt):
    if name in av:
        i = av.index(name); v = av[i+1]; del av[i:i+2]; return v
    return dflt
SIZE = _opt("--size", "256")
ONLY = _opt("--only", "")
TAG  = _opt("--tag", "injprobe")
if ONLY:
    keep = set(ONLY.split(","))
    CELLS = [c for c in CELLS if c[0] in keep or c[2] in keep]
MODELS = av or ["qwen2511", "klein9b"]

probe = {r["tag"]: r for r in json.load(open(f"{R}/out/inj_probe.json"))}

app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320)); app.det_model.det_thresh = 0.05
_c = {}
def emb(p):
    if p in _c: return _c[p]
    v = None; im = cv2.imread(p) if os.path.exists(p) else None
    if im is not None:
        f = app.get(im)
        if f:
            b = max(f, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            v = b.embedding / np.linalg.norm(b.embedding)
    _c[p] = v; return v
def cos(a, b): return None if (a is None or b is None) else float(a @ b)

SRC = f"{E}/src256/celeba/{ID}.png"
e_src = emb(SRC)

for model in MODELS:
    conds, po, so, missing = [], [], [], []
    for tag, run, cond, tau, prot_t in CELLS:
        swp = f"{run}/swaps/{model}/{ID}__{cond}.png"
        cln = f"{run}/swaps/{model}/{ID}__clean.png"
        if not os.path.exists(swp):
            missing.append(tag); continue
        # 공격측 s_id
        aj = (prot_t.format(id=ID).replace(".png", ".json") if prot_t
              else f"{run}/out/main/{cond}/{ID}.json")
        sid = json.load(open(aj)).get("s_id") if os.path.exists(aj) else None
        # 프로브측 ΔDiT
        rel = probe.get(tag, {}).get("rel")
        # 이 1장 기준 ISM / CIDR
        ic, ip = cos(e_src, emb(cln)), cos(e_src, emb(swp))
        cidr = (max(0.0, 1 - (1 - ic) / (1 - ip)) if (ic is not None and ip is not None) else None)
        lab = (f"{tag.split('_',1)[1]}  τ {tau}"
               + (f" · s_id {sid:+.3f}" if sid is not None else "")
               + (f" · ΔDiT {rel*100:.1f}%" if rel is not None else "")
               + (f" · ISM {ic:.3f}→{ip:.3f}" if (ic is not None and ip is not None) else "")
               + (f" · CIDR {cidr:.3f}" if cidr is not None else ""))
        conds.append(f"{cond}:{lab}")
        po += ["--prot-override", f"{cond}={prot_t or (run + '/out/main/{cond}/{id}.png')}"]
        so += ["--swap-override", f"{cond}={run}/swaps/{{model}}/{{id}}__{{cond}}.png"]
    if missing:
        print(f"[{model}] 합성 없음: {', '.join(missing)}", file=sys.stderr)
    cmd = [PY, f"{E}/tools/make_grid5.py", "--preset", "runlocal", "--run", TI,
           "--ids", ID, "--rows", "cond", "--models", model,
           "--conds", ",".join(conds), "--out", f"{R}/grids",
           "--tag", TAG, "--size", SIZE] + po + so
    subprocess.run(cmd, check=True, cwd=E)
