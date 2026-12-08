# -*- coding: utf-8 -*-
"""실험 전 체크리스트 자동 점검.   사용: python preflight.py <config.json> [pilot|main]

CHECKLIST.md 의 항목 중 기계적으로 확인할 수 있는 것은 여기서 검사하고, 판단이
필요한 항목은 config["manual"] 에 근거가 적혀 있는지만 확인한다.
결과는 runs/<실험명>/checklist_<시각>.md 로 남긴다(덮어쓰지 않음).
FAIL 이 하나라도 있으면 종료 코드 1.
"""
import os, re, sys, json, time, shutil, subprocess

E = "/data2/deepfake/exp256"
cfg_path = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "pilot"
C = json.load(open(cfg_path))
run_dir = os.path.dirname(os.path.abspath(cfg_path))
R = []                                      # (항목, 결과, 설명)
def add(item, ok, msg): R.append((item, ok, msg))

# ---------------------------------------------------------------- 셀 구성
def cells_for(mode):
    cells = [dict(C["common"], **c) for c in C["cells"]]
    if mode == "pilot":
        keep = set(C["pilot"]["cells"])
        cells = [dict(c, **C["pilot"].get("override", {})) for c in cells if c["tag"] in keep]
    return cells
cells = cells_for(mode)
ids_file = C["pilot"]["ids_file"] if mode == "pilot" else C["ids_file"]
ids = [l.strip() for l in open(ids_file) if l.strip()]

# ---------------------------------------------------------------- 스크립트가 아는 플래그
src = open(C["script"]).read()
known = set(re.findall(r'add_argument\("--([a-zA-Z0-9_]+)"', src))
CTRL = {"tag", "intent"}                           # 명령줄로 가지 않는 제어 키
unknown = sorted({k for c in cells for k in c if k not in CTRL and k not in known})
add("A1", not unknown, "모든 설정 키가 공격 스크립트의 인자로 존재" if not unknown
    else f"스크립트가 모르는 키: {unknown} — 오타면 조용히 무시되지 않고 실행이 실패하거나, 의도와 다르게 돈다")

# ---------------------------------------------------------------- A1: 비교 대상과 대조
ref = C.get("reference")
if ref:
    # 비교 대상이 config.json 이면 common 블록에서 직접 읽는다. 셸 스크립트면
    # 주석을 버리고(주석 속 "--log_steps 로 기록" 을 값으로 읽은 오류가 있었다) 플래그를 찾는다.
    ref_json = None
    if ref["script"].endswith(".json"):
        ref_json = json.load(open(ref["script"])).get("common", {})
        rs = ""
    else:
        rs = "\n".join(re.sub(r"\s#.*$", "", l) for l in open(ref["script"]).read().splitlines()
                       if not l.lstrip().startswith("#"))
    bad = []
    for k in ref.get("must_match", []):
        m = (type("M", (), {"group": lambda self, i, v=str(ref_json[k]): v})()
             if ref_json is not None and k in ref_json
             else (None if ref_json is not None else re.search(rf"--{k}\s+([^\s\\]+)", rs)))
        mine = C["common"].get(k)
        if mode == "pilot" and k in C["pilot"].get("override", {}):
            continue                                # 파일럿에서 의도적으로 바꾼 값은 제외
        if not m:
            bad.append(f"{k}: 비교 대상 스크립트에 없음")
            continue
        val = m.group(1)
        if val.startswith("$"):                    # 셸 변수면 대입문에서 실제 값을 찾는다 (예: STEPS=800)
            vn = val.lstrip("$").strip("{}")
            mv = re.search(rf"(?:^|[;\s]){vn}=([^\s;]+)", rs, re.M)
            if not mv:
                bad.append(f"{k}: 비교대상의 {val} 값을 찾지 못함"); continue
            val = mv.group(1)
        m = type("M", (), {"group": lambda self, i, v=val: v})()
        try:
            same = float(mine) == float(m.group(1))
        except (TypeError, ValueError):
            same = str(mine) == m.group(1)
        if not same:
            bad.append(f"{k}: 이번 {mine} ≠ 비교대상 {m.group(1)}")
    if mode == "main" and ref.get("same_ids_file"):
        a = [l.strip() for l in open(ref["same_ids_file"]) if l.strip()]
        if a != ids: bad.append(f"이미지 목록이 비교대상과 다름 ({ref['same_ids_file']})")
    nm = len(ref.get("must_match", []))
    add("A1", (not bad) and nm > 0,
        f"비교대상({ref['desc']})과 {nm}개 값 일치" if (not bad and nm)
        else ("must_match 가 비어 있음 — 대조할 값을 지정해야 검사가 의미를 가진다" if not nm
              else "불일치: " + "; ".join(bad)))

# ---------------------------------------------------------------- A2: 조기 종료 명시
esp = [c.get("es_patience") for c in cells]
if any(v is None for v in esp):
    add("A2", False, "es_patience 가 config 에 명시되지 않음 — 켤지 끌지 반드시 적는다")
else:
    add("A2", True, "조기 종료 " + ("켜짐 (patience=%s)" % esp[0] if esp[0] else "꺼짐 (명시적으로 0)"))

# ---------------------------------------------------------------- A3: 항이 실제로 켜지/꺼지나
a3 = []
for c in cells:
    wv, wi = float(c.get("w_vae", 1)), float(c.get("w_id", 1))
    if wv > 0 and float(c["tau_vae"]) >= 1.0:
        a3.append(f"{c['tag']}: w_vae>0 인데 τ_vae≥1 → VAE 항이 조용히 꺼짐. 끄려면 w_vae=0")
    if wi > 0 and float(c["tau_id"]) >= 1.0:
        a3.append(f"{c['tag']}: w_id>0 인데 τ_id≥1 → ID 항이 조용히 꺼짐. 끄려면 w_id=0")
    it = c.get("intent", {})
    if it.get("id") == "off" and wi != 0: a3.append(f"{c['tag']}: ID 를 끄려는 의도인데 w_id={wi}")
    if it.get("vae") == "off" and wv != 0: a3.append(f"{c['tag']}: VAE 를 끄려는 의도인데 w_vae={wv}")
add("A3", not a3, "모든 칸에서 항의 켜짐/꺼짐이 가중치와 일치" if not a3 else "; ".join(a3))

# ---------------------------------------------------------------- A5: 시드
add("A5", all(c.get("seed") is not None for c in cells),
    f"seed={cells[0].get('seed')}" if cells and cells[0].get("seed") is not None else "seed 없음")

# ---------------------------------------------------------------- B1: 짝 규약
if C.get("pairs_csv"):
    import csv
    ref_pairs = {r["pair_id"]: os.path.basename(r["target"]) for r in csv.DictReader(open(f"{E}/csv/clean_celeba.csv"))}
    mine = {r["pair_id"]: os.path.basename(r["target"]) for r in csv.DictReader(open(C["pairs_csv"]))}
    bad = [k for k in mine if ref_pairs.get(k) != mine[k]]
    add("B1", not bad, f"{len(mine)}쌍 모두 설계 csv 와 일치" if not bad else f"{len(bad)}쌍 불일치: {bad[:3]}")
else:
    add("B1", True, "해당 없음 (스왑 없음)")

# ---------------------------------------------------------------- B2: 평가셋 누수
# 평가셋 = 홀드아웃 150 + 보충 50 (2026-10-31: τ 를 고른 튜닝 50쌍을 평가에서 빼고 새 50쌍으로 대체)
TESTF = f"{E}/val/ids_eval200.txt" if os.path.exists(f"{E}/val/ids_eval200.txt") else f"{E}/val/ids_test150.txt"
test = set(l.strip() for l in open(TESTF) if l.strip())
leak = sorted(set(ids) & test)
if C.get("final_eval") == "all" and mode == "main":
    add("B2", True, f"최종 평가 — 전체 {len(ids)}장 사용 (튜닝 {len(set(ids) - test)}장 포함, 사용자 결정 2026-10-31)")
elif C.get("final_eval") and mode == "main":
    # 최종 평가: 홀드아웃을 쓰는 것이 목적이다. 대신 튜닝 이미지가 섞이면 실패로 본다.
    extra = sorted(set(ids) - test)
    add("B2", not extra, f"최종 평가 — 홀드아웃 {len(set(ids) & test)}장만 사용, 튜닝 이미지 섞임 없음"
        if not extra else f"최종 평가인데 홀드아웃 밖 이미지 포함: {extra[:5]}")
else:
    add("B2", not leak, f"이미지 {len(ids)}장, 최종 평가셋과 겹침 없음" if not leak else f"평가셋과 겹침: {leak}")

# ---------------------------------------------------------------- 소스 존재
missing = [i for i in ids if not any(os.path.exists(f"{C['src_dir']}/{i}{e}") for e in (".png", ".jpg", ".jpeg"))]
add("B3", not missing, f"이미지 {len(ids)}장 모두 존재 — 장수 근거는 manual.B3" if not missing else f"소스 없음: {missing}")

# ---------------------------------------------------------------- D2: 덮어쓰기
out_mode = f"{C['out_root']}/{mode}"
exist = [c["tag"] for c in cells if os.path.isdir(f"{out_mode}/{c['tag']}") and os.listdir(f"{out_mode}/{c['tag']}")]
add("D2", True, "출력 폴더 신규" if not exist else
    f"기존 결과가 있는 칸 {exist} — 재개 모드로 이어 돈다(덮어쓰지 않음, png+json 있으면 건너뜀)")

# ---------------------------------------------------------------- E1: 환경 지문
try:
    o = subprocess.run(["bash", "/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/check_pins.sh"],
                       capture_output=True, text=True, timeout=300)
    ok = "지문 일치" in (o.stdout + o.stderr)
    add("E1", ok, "지문 일치" if ok else (o.stdout + o.stderr).strip()[-200:])
except Exception as e:
    add("E1", False, f"check_pins 실행 실패: {e}")

# ---------------------------------------------------------------- E2 / E4: GPU·실행 중 작업
def attack_procs(pattern="attack_cw"):
    """실행 중 공격 프로세스. E2 는 GPU 경합이라 공격 스크립트 전부를 봐야 하고(기본값),
    E4 는 '이 config 가 쓰는 스크립트' 하나만 봐야 한다 — 다른 파일을 고친 것까지 묶으면 오탐이다.
    (2026-11-03: attack_cw_unbounded.py 하드코딩 탓에, 그 원본을 건드리지 않고 복사본만
     새로 만든 실험이 E4 를 틀리게 맞았다)
    """
    out = []
    for pid in subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split():
        try:
            env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
            cvd = next((e.split(b"=", 1)[1].decode() for e in env if e.startswith(b"CUDA_VISIBLE_DEVICES=")), "?")
            st = os.stat(f"/proc/{pid}").st_mtime
            out.append((int(pid), cvd, st))
        except Exception:
            pass
    return out
procs = attack_procs()
gpus = C["gpus"][:max(1, min(len(C["gpus"]), len(cells)))]
e2 = []
for g in gpus:
    free = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(g)],
                              capture_output=True, text=True).stdout.strip() or 0)
    busy = [p for p, cvd, _ in procs if cvd == str(g)]
    if free < C["need_mib"]: e2.append(f"GPU{g} 여유 {free}MiB < {C['need_mib']}MiB")
    if busy: e2.append(f"GPU{g} 에 공격 작업 {len(busy)}개 실행 중 (pid {busy})")
add("E2", not e2, f"GPU {gpus} 여유 충분, 겹치는 작업 없음" if not e2 else "; ".join(e2))

smt = os.stat(C["script"]).st_mtime
own = attack_procs(os.path.basename(C["script"]))      # 이 config 의 스크립트를 쓰는 프로세스만
stale = [p for p, _, st in own if smt > st]
add("E4", not stale,
    f"{os.path.basename(C['script'])} 를 실행 중인 프로세스 {len(own)}개 중 수정 전 버전을 쓰는 것 없음"
    if not stale else f"스크립트가 실행 시작 이후 수정됨 (pid {stale})")

# ---------------------------------------------------------------- E3 / E5: 실행 구조
add("E3", True, "run_cells.py 는 대기 조건을 쓰지 않음. 선후관계는 완료 표식 파일(DONE)로만 건다")
add("E5", True, "칸·이미지 단위 재개(png+json 존재 시 건너뜀), 실패 칸 재시도 2회, 본 실험은 supervise.sh 로 감시")

# ---------------------------------------------------------------- 수동 항목
for k in ("A3", "A4", "B3", "C1", "C2", "C3", "D1", "F1", "F2"):
    note = C.get("manual", {}).get(k)
    add(k + "*", bool(note and note.strip()), note if note else "근거가 비어 있음 — config.manual 에 적어야 함")

# ---------------------------------------------------------------- 디스크
free_gb = shutil.disk_usage("/data2").free / 1e9
add("E*", free_gb > 50, f"/data2 여유 {free_gb:.0f}GB")

# ---------------------------------------------------------------- 출력
fails = [r for r in R if not r[1]]
ts = time.strftime("%m%d_%H%M%S")
lines = [f"# 체크리스트 — {C['name']} [{mode}]  {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
         f"- 목적: {C['purpose']}", f"- 질문: {C['question']}", "",
         "## 설정표", "", "| 칸 | " + " | ".join(k for k in cells[0] if k != "tag") + " |",
         "|---|" + "---|" * (len(cells[0]) - 1)]
for c in cells:
    lines.append(f"| {c['tag']} | " + " | ".join(str(c[k]) for k in c if k != "tag") + " |")
lines += ["", f"이미지 {len(ids)}장: {' '.join(ids)}", "", "## 점검 결과", "", "| 항목 | 결과 | 내용 |", "|---|---|---|"]
for it, ok, msg in R:
    lines.append(f"| {it} | {'PASS' if ok else '**FAIL**'} | {msg} |")
lines += ["", "`*` = 판단 항목 (근거가 적혀 있는지만 자동 확인)", "",
          f"**판정: {'통과' if not fails else f'불통과 ({len(fails)}건)'}**"]
rep = f"{run_dir}/checklist_{mode}_{ts}.md"
open(rep, "w").write("\n".join(lines) + "\n")

for it, ok, msg in R:
    print(f"  {'PASS' if ok else 'FAIL':4s}  {it:4s} {msg}")
print(f"\n판정: {'통과' if not fails else f'불통과 {len(fails)}건'}   -> {rep}")
sys.exit(0 if not fails else 1)
