# -*- coding: utf-8 -*-
"""tau_lo256 T1 확인.  사용: python check_t1.py   (모두 통과하면 ALL PASS, 아니면 종료 코드 1)

계획: exp256/results/PLAN_tau256_gan_diff.md v3 Task T1
- pair1.csv 데이터 행 == 정본 csv/clean_celeba.csv 의 img00000025 행 (CR 제거 후 바이트 동일)
- config.cells 35칸의 (τ_vae, τ_id) == 7×5 격자, 첫 칸 V065_I065
- config.common == eot_ablate common (τ·seed 제외), eot_k == B_k4m25 칸의 4, seed == 17730
- out/{pilot,main}/V065_I065/img00000025.{png,json} == B_k4m25 원본(md5), s_vae·s_id ≤ 0.651, viol 0
"""
import os, sys, json, hashlib

E = "/data2/deepfake/exp256"
R = f"{E}/runs/tau_lo256"
SID = "img00000025"
TV = [0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35]
TI = [0.65, 0.50, 0.35, 0.20, 0.05]
MUST = ["eps", "eot_min", "steps", "bsearch", "c_init", "lr", "es_patience", "es_tol", "r50_only", "w_vae", "w_id"]
fails = []
def check(name, cond, msg=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f" — {msg}" if msg and not cond else ""))
    if not cond: fails.append(name)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
def lines(p): return [l.strip() for l in open(p) if l.strip()]

# 1) 짝
try:
    canon = [l.rstrip("\r\n").rstrip("\r") for l in open(f"{E}/csv/clean_celeba.csv", newline="")]
    canon = [l.replace("\r", "") for l in canon]
    mine = open(f"{R}/pair1.csv", newline="").read()
    check("pair1.csv 에 CR 없음", "\r" not in mine)
    ml = mine.rstrip("\n").split("\n")
    row = [l for l in canon if l.startswith(SID + ",")]
    check("pair1.csv = 정본 헤더 + img00000025 행", ml == [canon[0]] + row and len(row) == 1, f"{ml} vs {row}")
    check("타깃 img00029973", len(row) == 1 and row[0].endswith("/img00029973.png"))
except Exception as e:
    check("pair1.csv", False, repr(e))

# 2) 목록
for f in ("ids_main.txt", "ids_pilot.txt"):
    try: check(f"{f} == [{SID}]", lines(f"{R}/{f}") == [SID])
    except Exception as e: check(f, False, repr(e))
check("소스 존재", os.path.exists(f"{E}/src256/celeba/{SID}.png"))

# 3) config
try:
    C = json.load(open(f"{R}/config.json"))
    ref = json.load(open(f"{E}/runs/eot_ablate/config.json"))
    want = [(v, i) for v in TV for i in TI]
    got = [(c.get("tau_vae"), c.get("tau_id")) for c in C["cells"]]
    check("35칸 τ == 7×5 격자(행 τ_vae, 열 τ_id 순서)", got == want, f"{got[:3]}…")
    check("태그 V{τv}_I{τi}", [c["tag"] for c in C["cells"]] ==
          [f"V{round(v*100):03d}_I{round(i*100):03d}" for v, i in want])
    check("첫 칸 V065_I065", C["cells"][0]["tag"] == "V065_I065")
    rc = {k: v for k, v in ref["common"].items() if k not in ("tau_vae", "tau_id", "seed")}
    mc = {k: v for k, v in C["common"].items() if k not in ("eot_k", "seed")}
    check("common == eot_ablate common (τ·seed 제외, eot_k 별도)", mc == rc, f"{mc} vs {rc}")
    bk = next(c for c in ref["cells"] if c["tag"] == "B_k4m25")
    check("eot_k == B_k4m25 의 4, eot_min 0.25", C["common"].get("eot_k") == bk["eot_k"] == 4
          and C["common"]["eot_min"] == bk["eot_min"] == 0.25)
    k = lines(ref["ids_file"]).index(SID)
    check("seed == 7730 + 1000·k(eot_ablate 목록 위치) == 17730",
          C["common"]["seed"] == ref["common"]["seed"] + 1000 * k == 17730, f"k={k}")
    check("셀에 τ 외 키 없음", all(set(c) <= {"tag", "tau_vae", "tau_id", "intent"} for c in C["cells"]))
    check("must_match 11개", sorted(C["reference"]["must_match"]) == sorted(MUST))
    check("reference = eot_ablate config", C["reference"]["script"] == f"{E}/runs/eot_ablate/config.json")
    check("gpus == [] (로컬 게이트 없음 → 원격만)", C["gpus"] == [])
    m65 = json.load(open(f"{E}/runs/main_c065/config.json"))["remote"]
    check("remote == main_c065 (root 만 다름)",
          {k: v for k, v in C["remote"].items() if k != "root"} == {k: v for k, v in m65.items() if k != "root"}
          and C["remote"]["root"] == "/home/deepfake/exp256_assist/tau_lo256")
    check("pilot.cells == [V065_I065]", C["pilot"]["cells"] == ["V065_I065"])
    check("script·python·src == eot_ablate", all(C[x] == ref[x] for x in ("script", "python", "src_dir")))
    check("pairs_csv == pair1.csv", C.get("pairs_csv") == f"{R}/pair1.csv")
    check("out_root", C["out_root"] == f"{R}/out")
except Exception as e:
    check("config.json", False, repr(e))

# 4) 0.65/0.65 재사용 자산
src = f"{E}/runs/eot_ablate/out/main/B_k4m25/{SID}"
for mode in ("pilot", "main"):
    dst = f"{R}/out/{mode}/V065_I065/{SID}"
    try:
        check(f"{mode}/V065_I065 png·json == B_k4m25 (md5)",
              md5(dst + ".png") == md5(src + ".png") and md5(dst + ".json") == md5(src + ".json"))
        j = json.load(open(dst + ".json")); a = j["args"]
        check(f"{mode} s_vae {j['s_vae']:.4f} ≤ 0.651, s_id {j['s_id']:.4f} ≤ 0.651, viol 0",
              j["s_vae"] <= 0.651 and j["s_id"] <= 0.651 and j["viol"] == 0)
        check(f"{mode} args: eot_k 4, eot_min 0.25, bsearch 10, seed 7730 @k=10 (실효 17730), τ .65/.65",
              a["eot_k"] == 4 and a["eot_min"] == 0.25 and a["bsearch"] == 10 and a["seed"] == 7730
              and lines(a["sids_file"]).index(SID) == 10 and a["tau_vae"] == 0.65 and a["tau_id"] == 0.65)
        check(f"{mode} args 의 must_match 값 == config",
              all((float(a[x]) == float(C["common"][x])) if not isinstance(a[x], bool) else a[x] == C["common"][x]
                  for x in MUST))
    except Exception as e:
        check(f"{mode}/V065_I065", False, repr(e))
check("provenance.tsv 에 출처 기록", os.path.exists(f"{R}/provenance.tsv")
      and src in open(f"{R}/provenance.tsv").read())

print("\nALL PASS" if not fails else f"\nFAIL {len(fails)}건: {fails}")
sys.exit(1 if fails else 0)
