# -*- coding: utf-8 -*-
"""tau_v035_i005 채점 + 정본 5열 그리드.

행 = 조건 3개. 새 칸과, 같은 표준 스왑 배치인 tau_id_070 의 기준 칸 2개를 함께 본다.
렌더는 tools/make_grid5.py (열 구성 고정).
"""
import json, os, subprocess, sys
import numpy as np, cv2
from insightface.app import FaceAnalysis

E="/data2/deepfake/exp256"; R=f"{E}/runs/tau_v035_i005"; TI=f"{E}/runs/tau_id_070"
IR="/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
PY="/data2/cache/pipeline/envs/frscore/bin/python"
ID="img00000002"; TH=0.238
MODELS=["qwen2509","qwen2511","klein4b","klein9b"]
# (cond, 라벨, run)
CELLS=[("V070_I070","τ 0.70/0.70  (기준·얕음)",TI),
       ("V070_Im020","τ 0.70/-0.20 (ID만 깊음)",TI),
       ("V035_I005","τ 0.35/0.05  (신규·둘 다 깊음)",R)]

app=FaceAnalysis(name="antelopev2",root=IR,providers=["CPUExecutionProvider"],
                 allowed_modules=["detection","recognition"])
app.prepare(ctx_id=-1,det_size=(320,320)); app.det_model.det_thresh=0.05
_c={}
def emb(p):
    if p in _c: return _c[p]
    v=None; im=cv2.imread(p) if os.path.exists(p) else None
    if im is not None:
        f=app.get(im)
        if f:
            b=max(f,key=lambda x:(x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            v=b.embedding/np.linalg.norm(b.embedding)
    _c[p]=v; return v
def cos(a,b): return None if (a is None or b is None) else float(a@b)
def psnr(p,q):
    A=cv2.imread(p); B=cv2.imread(q)
    if A is None or B is None: return None
    if A.shape!=B.shape: B=cv2.resize(B,(A.shape[1],A.shape[0]),interpolation=cv2.INTER_AREA)
    m=((A.astype(float)-B.astype(float))**2).mean()
    return 99.0 if m<=1e-12 else float(10*np.log10(255.0**2/m))
f3=lambda v,f="{:.3f}": "–" if v is None else f.format(v)

SRC=f"{E}/src256/celeba/{ID}.png"; e_src=emb(SRC)
sw=lambda run,m,c: f"{run}/swaps/{m}/{ID}__{c}.png"
prot=lambda run,c: f"{run}/out/main/{c}/{ID}.png"

L=[f"# tau_v035_i005 — τ_vae 0.35 / τ_id 0.05 파일럿 ({ID}, DiT 4모델)\n",
   "실효 시드 전 칸 동일(idx 0, --seed 7730). 기준 칸은 tau_id_070(동일 표준 스왑 배치).\n",
   "\n## 0. 보호본 (공격측)\n",
   "| 칸 | s_vae | s_id | L∞ | L2 | 보호본 PSNR | c |","|---|---|---|---|---|---|---|"]
atk={}
for c,lab,run in CELLS:
    p=f"{run}/out/main/{c}/{ID}.json"
    j=json.load(open(p)) if os.path.exists(p) else {}
    atk[c]=j
    L.append(f"| {lab} | {f3(j.get('s_vae'))} | {f3(j.get('s_id'),'{:+.3f}')} | {f3(j.get('Linf'),'{:.0f}')} | "
             f"{f3(j.get('L2'),'{:.2f}')} | {f3(j.get('PSNR'),'{:.2f}')} | {f3(j.get('c'),'{:.1f}')} |")

res={}
for m in MODELS:
    # clean 은 각 행이 속한 런에서 — 두 런 모두 표준 세트와 일치해야 한다
    ics={run: cos(e_src, emb(sw(run,m,"clean"))) for run in {c[2] for c in CELLS}}
    icr=ics[R]
    L.append(f"\n\n## {m}   clean ISM {f3(icr,'{:.4f}')}"
             +("" if (icr is not None and icr>=TH) else "   **무효 — 원본합성이 소스 신원을 담지 않음**")+"\n")
    L.append("| 칸 | 출력cos↓ | 출력PSNR↓ | ISM↓ | 인식 | CIDR↑ |")
    L.append("|---|---|---|---|---|---|")
    for c,lab,run in CELLS:
        ic=ics[run]
        ip=cos(e_src,emb(sw(run,m,c))); oc=cos(emb(sw(run,m,"clean")),emb(sw(run,m,c)))
        op=psnr(sw(run,m,"clean"),sw(run,m,c))
        cd=(max(0.0,1-(1-ic)/(1-ip)) if (ic is not None and ip is not None) else None)
        res[f"{m}|{c}"]=dict(ism_c=ic,ism_p=ip,out_cos=oc,out_psnr=op,cidr=cd)
        rec="–" if ip is None else ("O" if ip>=TH else "X")
        L.append(f"| {lab} | {f3(oc)} | {f3(op,'{:.2f}')} | {f3(ip,'{:.4f}')} | {rec} | {f3(cd)} |")
open(f"{R}/RESULT.md","w").write("\n".join(L)+"\n")
json.dump(res,open(f"{R}/RESULT.json","w"),ensure_ascii=False,indent=1)
print("\n".join(L))

# ---- 정본 5열 그리드 ----
conds,po,so=[],[],[]
for c,lab,run in CELLS:
    j=atk[c]
    extra=(f" · s_id {j['s_id']:+.3f}" if j.get("s_id") is not None else "")+ \
          (f" · L∞ {j['Linf']:.0f}" if j.get("Linf") is not None else "")
    conds.append(f"{c}:{lab}{extra}")
    po += ["--prot-override", f"{c}={run}/out/main/{{cond}}/{{id}}.png"]
    so += ["--swap-override", f"{c}={run}/swaps/{{model}}/{{id}}__{{cond}}.png"]
for size,tag in ((256,""),(448,"zoom")):
    cmd=[PY,f"{E}/tools/make_grid5.py","--preset","runlocal","--run",R,
         "--ids",ID,"--rows","cond","--models",",".join(MODELS),
         "--conds",",".join(conds),"--out",f"{R}/grids","--size",str(size)] \
        + (["--tag",tag] if tag else []) + po + so
    subprocess.run(cmd,check=True,cwd=E)
