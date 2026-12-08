#!/bin/bash
# 파일럿 -> 기계적 검증 -> 본실험.  검증 실패 시 본실험을 띄우지 않는다.
set -u
E=/data2/deepfake/exp256
R=$E/runs/eot_ablate
CFG=$R/config.json
PY=/home/deepfake/miniforge3/envs/instantid/bin/python

echo "=== [1/3] 파일럿 (2장 x 3칸) $(date) ==="
$PY $E/run_cells.py $CFG pilot

echo "=== [2/3] 파일럿 검증 $(date) ==="
$PY - <<'PYEOF'
import json, glob, sys, os
R="/data2/deepfake/exp256/runs/eot_ablate"
want={"A_k1":(1,0.25),"B_k4m25":(4,0.25),"D_k4m10":(4,0.10)}
bad=[]
for tag,(k,mn) in want.items():
    fs=sorted(glob.glob(f"{R}/out/pilot/{tag}/*.json"))
    if len(fs)<2: bad.append(f"{tag}: json {len(fs)}개 (2개여야 함)"); continue
    for f in fs:
        d=json.load(open(f)); a=d.get("args",{})
        if a.get("eot_k")!=k:        bad.append(f"{tag}/{os.path.basename(f)}: eot_k={a.get('eot_k')} != {k}")
        if abs(a.get("eot_min",-9)-mn)>1e-9: bad.append(f"{tag}/{os.path.basename(f)}: eot_min={a.get('eot_min')} != {mn}")
        for key,val in [("tau_vae",0.65),("tau_id",0.65),("bsearch",10),("steps",800),("seed",7730)]:
            if a.get(key)!=val: bad.append(f"{tag}/{os.path.basename(f)}: {key}={a.get(key)} != {val}")
    print(f"  {tag}: n={len(fs)}  viol={[round(json.load(open(f))['viol'],5) for f in fs]}  "
          f"라운드={[json.load(open(f))['rounds_run'] for f in fs]}  "
          f"s_vae={[round(json.load(open(f))['s_vae'],4) for f in fs]}  "
          f"s_id={[round(json.load(open(f))['s_id'],4) for f in fs]}  "
          f"Linf={[json.load(open(f))['Linf'] for f in fs]}")
if bad:
    print("검증 실패:"); [print("   ", b) for b in bad]; sys.exit(1)
print("검증 통과 — 설정이 기록대로 반영됨")
PYEOF
if [ $? -ne 0 ]; then echo "파일럿 검증 실패 — 본실험 중단"; exit 1; fi

echo "=== [3/3] 본실험 (20장 x 3칸) $(date) ==="
$PY $E/preflight.py $CFG main || { echo "preflight main 실패"; exit 1; }
$PY $E/run_cells.py $CFG main
echo "=== 완료 $(date) ==="
