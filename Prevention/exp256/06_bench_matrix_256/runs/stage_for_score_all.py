# -*- coding: utf-8 -*-
"""tau_deep_256 / tau_id_070 산출물을 score_all.py 가 읽는 레이아웃으로 스테이징(심링크).
score_all.py 는 수정하지 않는다."""
import os, sys, shutil

E = "/data2/deepfake/exp256"

SPECS = {
 "taudeep256": dict(
    run=f"{E}/runs/tau_deep_256",
    ids=["img00000002","img00000009","img00000011","img00000017","img00000038"],
    models=["qwen2511","klein9b"],
    # (tag, 보호본 디렉터리, 표시명)
    conds=[("T065",   f"{E}/runs/eot_ablate/out/main/B_k4m25", "tau 0.65/0.65"),
           ("A_V50",  None, "A 0.50/0.65"), ("B_V35", None, "B 0.35/0.65"),
           ("C_V20",  None, "C 0.20/0.65"), ("D_I35", None, "D 0.65/0.35"),
           ("E_V35I35", None, "E 0.35/0.35"), ("F_V20I20", None, "F 0.20/0.20")]),
 "tauid070": dict(
    run=f"{E}/runs/tau_id_070",
    ids=["img00000002"],
    models=["qwen2509","qwen2511","klein4b","klein9b"],
    conds=[("V065_I065", None, "0.65/0.65 대조"), ("V070_I070", None, "0.70/0.70"),
           ("V070_I050", None, "0.70/0.50"),      ("V070_I035", None, "0.70/0.35"),
           ("V070_I020", None, "0.70/0.20"),      ("V070_I000", None, "0.70/0.00"),
           ("V070_Im020", None, "0.70/-0.20")]),
}

def link(src, dst):
    if not os.path.exists(src): return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(dst) or os.path.exists(dst): os.remove(dst)
    os.symlink(os.path.realpath(src), dst); return True

for ds, sp in SPECS.items():
    run = sp["run"]
    for d in (f"{E}/src256/{ds}", f"{E}/prot/{ds}", f"{E}/swaps/{ds}"):
        shutil.rmtree(d, ignore_errors=True)
    open(f"{E}/ids_{ds}.txt","w").write("\n".join(sp["ids"])+"\n")
    n_src=n_prot=n_sw=0; miss=[]
    for i in sp["ids"]:
        n_src += link(f"{E}/src256/celeba/{i}.png", f"{E}/src256/{ds}/{i}.png")
        for m in sp["models"]:
            if not link(f"{run}/swaps/{m}/{i}__clean.png", f"{E}/swaps/{ds}/clean/{m}/{i}.png"):
                miss.append(f"clean/{m}/{i}")
            else: n_sw += 1
        for tag, pdir, _ in sp["conds"]:
            pdir = pdir or f"{run}/out/main/{tag}"
            if not link(f"{pdir}/{i}.png", f"{E}/prot/{ds}/{tag}/{i}.png"): miss.append(f"prot {tag}/{i}")
            else: n_prot += 1
            for m in sp["models"]:
                if not link(f"{run}/swaps/{m}/{i}__{tag}.png", f"{E}/swaps/{ds}/{tag}/{m}/{i}.png"):
                    miss.append(f"{tag}/{m}/{i}")
                else: n_sw += 1
    print(f"[{ds}] 소스 {n_src} · 보호본 {n_prot} · 스왑 {n_sw}  누락 {len(miss)}")
    for x in miss[:10]: print("   누락:", x)
