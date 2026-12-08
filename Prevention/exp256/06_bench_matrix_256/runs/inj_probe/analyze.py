# -*- coding: utf-8 -*-
"""inj_probe 판정 — 주입 신호가 s_vae 로 설명되는가, τ_id 축에서 독립적으로 움직이는가."""
import json, os
import numpy as np
E="/data2/deepfake/exp256"; R=f"{E}/runs/inj_probe"; ID="img00000002"
res={r["tag"]:r for r in json.load(open(f"{R}/out/inj_probe.json"))}

JS={"TD_T065":f"{E}/runs/eot_ablate/out/main/B_k4m25",
    **{f"TD_{c}":f"{E}/runs/tau_deep_256/out/main/{c}" for c in
       ("A_V50","B_V35","C_V20","D_I35","E_V35I35","F_V20I20")},
    **{f"TI_{c}":f"{E}/runs/tau_id_070/out/main/{c}" for c in
       ("V065_I065","V070_I070","V070_I050","V070_I035","V070_I020","V070_I000","V070_Im020")}}
for t,d in JS.items():
    p=f"{d}/{ID}.json"
    if t in res and os.path.exists(p):
        j=json.load(open(p)); res[t]["s_id"]=j.get("s_id"); res[t]["Linf"]=j.get("Linf")
        res[t]["tau_vae"]=j.get("tau_vae"); res[t]["tau_id"]=j.get("tau_id")

VAXIS=["TD_T065","TD_A_V50","TD_B_V35","TD_C_V20"]            # s_vae 변함, s_id 고정
IAXIS=["TI_V070_I070","TI_V070_I050","TI_V070_I035","TI_V070_I020","TI_V070_I000","TI_V070_Im020"]
L=["# inj_probe 판정 — 주입 단 항은 독립 축인가\n",
   f"- 표본 {ID} · Qwen-Image-Edit-2511 헤드스왑 · 순전파 전용",
   f"- s_inj = cos(v_adv, v_clean), 시점×시드 {res['clean']['n']}회 평균. 낮을수록 궤적이 틀어짐\n",
   "| 칸 | τ_vae/τ_id | s_vae | s_id | L∞ | s_inj | ±sd | rel‖Δv‖ |","|---|---|---|---|---|---|---|---|"]
def row(t):
    r=res.get(t)
    if not r: return f"| {t} | 누락 |"
    tv,ti=r.get("tau_vae"),r.get("tau_id")
    tau="clean" if tv is None else f"{tv:.2f}/{ti:.2f}"
    sid="–" if r.get("s_id") is None else f"{r['s_id']:.3f}"
    li="–" if r.get("Linf") is None else f"{r['Linf']:.0f}"
    return (f"| {t} | {tau} | {r['s_vae']:.4f} | {sid} | {li} | "
            f"{r['s_inj']:.4f} | {r['s_inj_sd']:.4f} | {r['rel']:.4f} |")
for t in ["clean"]+VAXIS+["TD_D_I35","TD_E_V35I35","TD_F_V20I20"]+["TI_V065_I065"]+IAXIS:
    L.append(row(t))

def span(keys,f):
    v=[res[k][f] for k in keys if k in res]
    return (v[0]-v[-1]) if v else float("nan")
dV_inj, dI_inj = span(VAXIS,"s_inj"), span(IAXIS,"s_inj")
dV_vae, dI_vae = span(VAXIS,"s_vae"), span(IAXIS,"s_vae")
noise=float(np.mean([res[k]["s_inj_sd"] for k in IAXIS if k in res]))

L += ["\n## 판정\n",
 f"- τ_vae 사다리(T065→C_V20): s_vae {dV_vae:+.4f} 변할 때 s_inj {dV_inj:+.4f}",
 f"- τ_id 사다리(I070→Im020): s_vae {dI_vae:+.4f}(붙박이)인데 s_inj {dI_inj:+.4f}",
 f"- 측정 잡음(τ_id 사다리 sd 평균) {noise:.4f} · 판정선 3×sd = {3*noise:.4f}"]
ok = abs(dI_inj) > 3*noise
L.append(f"\n**{'통과 — 독립 축으로 보인다' if ok else '기각 — s_vae 로 설명된다(중복)'}**: "
         f"τ_id 축 변화폭 {abs(dI_inj):.4f} {'>' if ok else '≤'} 3×sd {3*noise:.4f}")
if abs(dV_inj)>1e-9:
    L.append(f"- 참고: τ_id 축 변화폭은 τ_vae 축의 {abs(dI_inj)/abs(dV_inj)*100:.0f}% 다.")
open(f"{R}/RESULT.md","w").write("\n".join(L)+"\n"); print("\n".join(L))
