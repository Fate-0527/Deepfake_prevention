# -*- coding: utf-8 -*-
"""파일럿 통과 기준 판정.   사용: python pilot_report.py <config.json>
CHECKLIST.md 의 '파일럿 통과 기준' 5개를 검사하고 본 실험 시간을 추정한다.
결과는 runs/<실험명>/pilot_report_<시각>.md 로 남긴다."""
import os, re, sys, json, glob, time

C = json.load(open(sys.argv[1]))
run_dir = os.path.dirname(os.path.abspath(sys.argv[1]))
OUT = f"{C['out_root']}/pilot"
ids = [l.strip() for l in open(C["pilot"]["ids_file"]) if l.strip()]
cells = [dict(C["common"], **c, **C["pilot"].get("override", {})) for c in C["cells"] if c["tag"] in C["pilot"]["cells"]]
R = []
def add(n, ok, msg): R.append((n, ok, msg))

secs = []
for c in cells:
    od = f"{OUT}/{c['tag']}"
    js = [json.load(open(f"{od}/{i}.json")) for i in ids if os.path.exists(f"{od}/{i}.json")]
    add(f"0 산출 [{c['tag']}]", len(js) == len(ids), f"{len(js)}/{len(ids)}장 생성")
    if not js: continue
    # 1) 제약 달성
    nv = [j["sid"] for j in js if j.get("viol", 1) > 1e-6]
    add(f"1 제약 달성 [{c['tag']}]", not nv,
        f"모든 이미지 viol=0 (s_vae={js[0]['s_vae']:.3f}, s_id={js[0]['s_id']:.3f})" if not nv else f"미달성: {nv}")
    # 2) json args 와 config 대조
    if "args" not in js[0]:
        add(f"2 설정 기록 [{c['tag']}]", False, "json 에 args 없음 — tools/patch_record_args.py 미적용")
    else:
        a = js[0]["args"]; bad = []
        for k, v in c.items():
            if k in ("tag", "intent"): continue
            got = a.get(k)
            try: same = (bool(got) == v) if isinstance(v, bool) else float(got) == float(v)
            except (TypeError, ValueError): same = str(got) == str(v)
            if not same: bad.append(f"{k}: config {v} ≠ 실행 {got}")
        add(f"2 설정 기록 [{c['tag']}]", not bad, f"config 의 {len(c)-1}개 값이 실행 인자와 일치" if not bad else "; ".join(bad))
    # 4) 로그 오류
    lg = open(f"{od}/run.log", errors="ignore").read() if os.path.exists(f"{od}/run.log") else ""
    err = [l for l in lg.splitlines() if re.search(r"Traceback|Error|CUDA out of memory|Killed", l)]
    add(f"4 로그 [{c['tag']}]", not err, "Traceback/Error 없음" if not err else err[0][:150])
    # [STEP] 로깅 확인 (요청한 경우)
    if c.get("log_steps"):
        n = len(re.findall(r"\[STEP\]", lg))
        add(f"4 스텝기록 [{c['tag']}]", n > 0, f"[STEP] {n}줄")
        # 제약 최초 달성 스텝
        first = {}
        for m in re.finditer(r"\[STEP\] sid=(\S+) rnd=0 step=(\d+) best_viol=([\d.]+)", lg):
            if float(m.group(3)) <= 1e-6 and m.group(1) not in first: first[m.group(1)] = int(m.group(2))
        add(f"  달성 스텝 [{c['tag']}]", True, f"라운드0에서 제약 최초 달성: {first or '없음'}")
    # 5) 소요시간
    rl = open(f"{OUT}/run.log").read()
    m = re.findall(rf"{re.escape(c['tag'])} 종료 rc=\d+ \S+ \((\d+)s\)", rl)
    if m: secs.append((c, int(m[-1])))

add("3 짝 검증", True, "해당 없음 (스왑 없음)" if not C.get("pairs_csv") else "verify_pairing.py 로 별도 확인")

# 5) 본 실험 시간 추정: 파일럿 1칸·1장·bsearch 를 본 실험 규모로 환산
if secs:
    c, s = secs[0]
    od = f"{OUT}/{c['tag']}"
    rr = [json.load(open(f"{od}/{i}.json")).get("rounds_run", int(c["bsearch"])) for i in ids
          if os.path.exists(f"{od}/{i}.json")]
    rounds = sum(rr) / len(rr) if rr else int(c["bsearch"])
    per_img = s / len(ids)                     # 이미지 1장·칸 1개당 실측 시간
    per_round = per_img / rounds               # 라운드당 실측 시간 (조기 종료 반영)
    main_cells = [dict(C["common"], **x) for x in C["cells"]]
    n_main = len([l for l in open(C["ids_file"]) if l.strip()])
    # 조기 종료를 쓰면 실제 라운드 수는 파일럿과 비슷하다고 가정, 아니면 bsearch 전체
    est_rounds = lambda x: rounds if x.get("es_patience") else int(x["bsearch"])
    tot = sum(per_round * est_rounds(x) * n_main for x in main_cells)
    wall = tot / len(C["gpus"])
    add("5 시간 추정", True, f"파일럿 {s}s, 실제 {rounds:.0f}라운드 (라운드당 {per_round:.0f}s) → 본 실험 "
        f"{len(main_cells)}칸 × {n_main}장 = 총 {tot/3600:.1f} GPU시간, GPU {len(C['gpus'])}개로 약 {wall/3600:.1f}시간"
        + (" (조기 종료 라운드 수는 τ 에 따라 달라질 수 있음)" if main_cells[0].get("es_patience") else ""))

fails = [r for r in R if not r[1]]
ts = time.strftime("%m%d_%H%M%S")
lines = [f"# 파일럿 보고 — {C['name']}  {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
         f"- 파일럿 칸: {', '.join(x['tag'] for x in cells)} / 이미지 {len(ids)}장",
         f"- 이유: {C['pilot'].get('why','')}", "", "| 기준 | 결과 | 내용 |", "|---|---|---|"]
lines += [f"| {n} | {'PASS' if ok else '**FAIL**'} | {msg} |" for n, ok, msg in R]
lines += ["", f"**판정: {'통과 — 승인 후 본 실험' if not fails else f'불통과 {len(fails)}건 — 본 실험 금지'}**"]
rep = f"{run_dir}/pilot_report_{ts}.md"
open(rep, "w").write("\n".join(lines) + "\n")
for n, ok, msg in R: print(f"  {'PASS' if ok else 'FAIL':4s}  {n:24s} {msg}")
print(f"\n판정: {'통과' if not fails else f'불통과 {len(fails)}건'}   -> {rep}")
sys.exit(0 if not fails else 1)
