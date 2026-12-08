# -*- coding: utf-8 -*-
"""이미지 단위 풀 러너.  사용: python run_pool.py <config.json> main [--dry]

run_cells.py 는 칸 단위로 GPU 를 나눠 칸이 하나면 GPU 하나만 쓴다. 이 러너는 (칸, 이미지) 를
작업 단위로 삼아 로컬 GPU 들과 원격 Blackwell 이 공유 큐에서 하나씩 가져간다.

- 시드 정합: 한 장씩 돌리므로 idx=0 이다. --seed 를 seed+1000·k (k=목록 내 위치) 로 넘겨
  목록 전체를 한 번에 돌린 것과 같은 라운드 시드(seed+1000·idx+rnd)를 쓴다.
- 반입: 워커별 스테이지 폴더에 만든 뒤 png → json 순서로 원자적 rename. 완료 판정은 png+json.
- 검증: 매 장마다 json 의 args 를 config 와 대조한다(seed 는 위 식과 대조). 어긋나면 반입하지 않는다.
- 원격: config.remote 가 있으면 Blackwell 워커를 둔다. 남의 연산 작업이 있으면 10분마다 다시 보고,
  처음 투입될 때 파일럿 출력 1장을 같은 시드로 재생성해 L2 상대차 l2_tol 이내인지 확인한다.
- 재개: png+json 이 있는 이미지는 건너뛴다. 끝나면 <out_root>/main/DONE.
"""
import os, sys, json, time, shlex, shutil, threading, subprocess, queue

cfg_path, mode = sys.argv[1], sys.argv[2]
assert mode == "main", "풀 러너는 본 실험 전용 (파일럿은 run_cells.py)"
DRY = "--dry" in sys.argv
C = json.load(open(cfg_path))
OUT = f"{C['out_root']}/{mode}"
STAGE = f"{C['out_root']}/.stage_{mode}"
PILOT_OUT = f"{C['out_root']}/pilot"
PROV = f"{OUT}/provenance.tsv"
ids = [l.strip() for l in open(C["ids_file"]) if l.strip()]
K = {s: k for k, s in enumerate(ids)}
pilot_ids = [l.strip() for l in open(C["pilot"]["ids_file"]) if l.strip()]
cells = [dict(C["common"], **c) for c in C["cells"]]
SEED0 = C["common"]["seed"]
R = C.get("remote")
CTRL = ("tag", "intent")

os.makedirs(OUT, exist_ok=True); os.makedirs(STAGE, exist_ok=True)
_loglock = threading.Lock()
def log(m):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
    with _loglock:
        print(line, flush=True)
        if not DRY:
            open(f"{OUT}/run.log", "a").write(line + "\n")

def done(tag, sid):
    return os.path.exists(f"{OUT}/{tag}/{sid}.png") and os.path.exists(f"{OUT}/{tag}/{sid}.json")

def attack_args(c, seed):
    a = []
    for k, v in c.items():
        if k in CTRL or k == "seed": continue
        if isinstance(v, bool):
            if v: a.append(f"--{k}")
        else:
            a += [f"--{k}", str(v)]
    return a + ["--seed", str(seed)]

def verify(js, c, seed):
    """json 에 기록된 실행 인자가 config 와 같은지. 어긋난 키 목록을 돌려준다."""
    a = js.get("args") or {}
    bad = []
    for k, v in c.items():
        if k in CTRL or k == "seed": continue
        got = a.get(k)
        if isinstance(v, float) or isinstance(got, float):
            if got is None or abs(float(got) - float(v)) > 1e-9: bad.append(f"{k}={got}≠{v}")
        elif got != v:
            bad.append(f"{k}={got}≠{v}")
    if a.get("seed") != seed: bad.append(f"seed={a.get('seed')}≠{seed}")
    return bad

def commit(tag, sid, src_dir, worker, sec):
    js = json.load(open(f"{src_dir}/{sid}.json"))
    c = next(x for x in cells if x["tag"] == tag)
    bad = verify(js, c, SEED0 + 1000 * K[sid])
    if bad:
        log(f"[{worker}] {tag}/{sid} 설정 불일치 — 반입 거부: {bad}")
        return False
    os.makedirs(f"{OUT}/{tag}", exist_ok=True)
    if done(tag, sid):
        res = "dup_kept_existing"
    else:
        for ext in ("png", "json"):                  # json 을 마지막에
            tmp = f"{OUT}/{tag}/.{sid}.{ext}.{worker}"
            shutil.copy2(f"{src_dir}/{sid}.{ext}", tmp)
            os.rename(tmp, f"{OUT}/{tag}/{sid}.{ext}")
        res = "ok"
    with _loglock:
        if not os.path.exists(PROV):
            open(PROV, "w").write("time\tworker\ttag\tsid\tk\tsec\tL2\tLinf\tviol\ts_vae\ts_id\tresult\n")
        open(PROV, "a").write(f"{time.strftime('%m-%d %H:%M')}\t{worker}\t{tag}\t{sid}\t{K[sid]}\t{sec:.0f}\t"
                              f"{js['L2']:.4f}\t{js['Linf']:.0f}\t{js['viol']:.4f}\t{js['s_vae']:.4f}\t"
                              f"{js['s_id']:.4f}\t{res}\n")
    log(f"[{worker}] {tag}/{sid} (k={K[sid]}) 완료 {sec:.0f}s  L2 {js['L2']:.3f} L∞ {js['Linf']:.0f} "
        f"viol {js['viol']:.3f}  s_vae {js['s_vae']:.3f} s_id {js['s_id']:.3f}  -> {res}")
    return True

# ── 작업 큐 ────────────────────────────────────────────────────────────────
Q = queue.Queue()
todo = [(c["tag"], s) for c in cells for s in ids if not done(c["tag"], s)]
for t in todo: Q.put(t)
attempts = {}
inflight = set()
_qlock = threading.Lock()

def take():
    with _qlock:
        while True:
            try: t = Q.get_nowait()
            except queue.Empty: return None
            if not done(*t):
                inflight.add(t); return t

def give_back(t, worker):
    with _qlock:
        inflight.discard(t)
        attempts[t] = attempts.get(t, 0) + 1
        if attempts[t] < 3:
            Q.put(t)
        else:
            log(f"[{worker}] {t[0]}/{t[1]} 3회 실패 — 포기 (DONE 이 남지 않는다)")

def finish(t):
    with _qlock: inflight.discard(t)

def nothing_left():
    with _qlock: return Q.empty() and not inflight

# ── 로컬 워커 ──────────────────────────────────────────────────────────────
def local_worker(g):
    name, fails = f"gpu{g}", 0
    od_root = f"{STAGE}/{name}"
    while True:
        t = take()
        if t is None: return
        tag, sid = t
        c = next(x for x in cells if x["tag"] == tag)
        od = f"{od_root}/{tag}"; os.makedirs(od, exist_ok=True); os.makedirs(f"{STAGE}/ids", exist_ok=True)
        one = f"{STAGE}/ids/{sid}.txt"; open(one, "w").write(sid + "\n")
        for ext in ("png", "json"):
            if os.path.exists(f"{od}/{sid}.{ext}"): os.remove(f"{od}/{sid}.{ext}")
        cmd = [C["python"], C["script"]] + attack_args(c, SEED0 + 1000 * K[sid]) + [
               "--sids_file", one, "--mapping_path", one, "--src_img_dir", C["src_dir"],
               "--out_dir", od, "--gpu", "0"]
        open(f"{od}/{sid}.cmd.txt", "w").write(f"CUDA_VISIBLE_DEVICES={g} PYTHONNOUSERSITE=1 "
                                              + " ".join(shlex.quote(x) for x in cmd) + "\n")
        log(f"[{name}] {tag}/{sid} (k={K[sid]}) 시작")
        t0 = time.time()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONNOUSERSITE="1")
        with open(f"{od}/{sid}.log", "a") as lf:
            rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        ok = (os.path.exists(f"{od}/{sid}.png") and os.path.exists(f"{od}/{sid}.json")
              and commit(tag, sid, od, name, time.time() - t0))
        if ok:
            finish(t); fails = 0
        else:
            fails += 1
            log(f"[{name}] {tag}/{sid} 실패 rc={rc} (연속 {fails})")
            give_back(t, name)
            if fails >= 3:
                log(f"[{name}] 연속 3회 실패 — 이 워커 퇴장"); return

# ── 원격 워커 (Blackwell) ──────────────────────────────────────────────────
def ssh(cmd, timeout=None):
    return subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=60",
                           "-p", R["port"], R["host"], cmd], capture_output=True, text=True, timeout=timeout)

def rsync(src, dst, extra=()):
    return subprocess.run(["rsync", "-a", *extra, "-e", f"ssh -p {R['port']}", src, dst],
                          capture_output=True, text=True).returncode

def remote_free():
    """남의 연산 작업이 없으면 True. 우리 프로세스는 명령줄에 exp256_assist 가 있다."""
    r = ssh("for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do "
            "tr '\\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q exp256_assist || echo other; done | wc -l",
            timeout=90)
    try: return r.returncode == 0 and int(r.stdout.strip()) == 0
    except ValueError: return False

def remote_setup():
    RD, RW = R["root"], R["weights"]
    ssh(f"mkdir -p {RD}/src {RD}/ids {RD}/out {RW} && "
        f"([ -f {RW}/irse101.tar ] || cp /tmp/irse101.tar {RW}/) && "
        f"([ -f {RW}/arcface_w600k_r50.onnx ] || cp /tmp/arcface_w600k_r50.onnx {RW}/)")
    rsync(C["script"], f"{R['host']}:{RD}/attack_cw_unbounded.py")
    lst = f"{STAGE}/remote_src.txt"
    open(lst, "w").write("\n".join(f"{s}.png" for s in sorted(set(ids) | set(pilot_ids))) + "\n")
    rsync(C["src_dir"] + "/", f"{R['host']}:{RD}/src/", (f"--files-from={lst}",))
    want = [subprocess.run(["md5sum", C["script"]], capture_output=True, text=True).stdout.split()[0],
            "b336459adfcf9541a7f762ea46962479", "3f35d5cf27e6adff446edaab8b473d0e"]
    got = ssh(f"md5sum {RD}/attack_cw_unbounded.py {RW}/irse101.tar {RW}/arcface_w600k_r50.onnx | cut -d' ' -f1; "
              f"ls {RD}/src | wc -l").stdout.split()
    ok = got[:3] == want and int(got[3]) == len(set(ids) | set(pilot_ids))
    log(f"[bw] 원격 준비 {'완료' if ok else '실패'} (md5 {'일치' if got[:3] == want else '불일치'}, 소스 {got[3] if len(got) > 3 else '?'}장)")
    return ok

def remote_run(c, sid, seed, sids_tag):
    """원격에서 한 장. 성공하면 로컬로 회수한 폴더를 돌려준다."""
    RD, tag = R["root"], c["tag"]
    one = f"{RD}/ids/{sid}.txt"
    rod = f"{RD}/out/{sids_tag}/{tag}"
    args = [R["python"], f"{RD}/attack_cw_unbounded.py"] + attack_args(c, seed) + [
            "--sids_file", one, "--mapping_path", one, "--src_img_dir", f"{RD}/src",
            "--out_dir", rod, "--gpu", "0", "--irse_ckpt", f"{R['weights']}/irse101.tar",
            "--r50_onnx", f"{R['weights']}/arcface_w600k_r50.onnx", "--antelope_root", R["antelope_root"]]
    ssh(f"mkdir -p {RD}/ids {rod} && echo {sid} > {one} && rm -f {rod}/{sid}.png {rod}/{sid}.json && "
        f"CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 " + " ".join(shlex.quote(a) for a in args)
        + f" >> {rod}/{sid}.log 2>&1")
    lod = f"{STAGE}/bw_{sids_tag}/{tag}"; os.makedirs(lod, exist_ok=True)
    for ext in ("png", "json", "log"):
        if os.path.exists(f"{lod}/{sid}.{ext}"): os.remove(f"{lod}/{sid}.{ext}")
        rsync(f"{R['host']}:{rod}/{sid}.{ext}", f"{lod}/")
    return lod if os.path.exists(f"{lod}/{sid}.png") and os.path.exists(f"{lod}/{sid}.json") else None

def remote_equivalence():
    c = cells[0]; sid = pilot_ids[0]
    ref_p = f"{PILOT_OUT}/{c['tag']}/{sid}.json"
    if not os.path.exists(ref_p):
        log("[bw] 동등성 기준(파일럿 출력) 없음 — 원격 미투입"); return False
    ref = json.load(open(ref_p))
    log(f"[bw] 동등성 검증: 파일럿 {c['tag']}/{sid} 를 같은 시드({SEED0})로 재생성")
    t0 = time.time()
    lod = remote_run(c, sid, SEED0, "equiv")
    if lod is None:
        log("[bw] 동등성 검증 실행 실패 — 원격 미투입"); return False
    got = json.load(open(f"{lod}/{sid}.json"))
    rel = abs(got["L2"] - ref["L2"]) / max(ref["L2"], 1e-9)
    ok = rel <= R.get("l2_tol", 0.05) and got["viol"] <= 1e-6
    log(f"[bw] 동등성: L2 로컬 {ref['L2']:.4f} / 원격 {got['L2']:.4f} (상대차 {rel*100:.2f}%), "
        f"s_vae {ref['s_vae']:.4f}/{got['s_vae']:.4f}, s_id {ref['s_id']:.4f}/{got['s_id']:.4f}, "
        f"viol {got['viol']:.4f}, {time.time()-t0:.0f}s -> {'통과' if ok else '불통과'}")
    return ok

def remote_worker():
    name, fails = "bw", 0
    if not remote_setup(): return
    validated = False
    while not nothing_left():
        if not remote_free():
            log("[bw] Blackwell 에 남의 작업 있음 — 10분 뒤 재확인")
            for _ in range(60):
                if nothing_left(): return
                time.sleep(10)
            continue
        if not validated:
            if not remote_equivalence():
                log("[bw] 원격 워커 퇴장"); return
            validated = True
        t = take()
        if t is None: return
        tag, sid = t
        c = next(x for x in cells if x["tag"] == tag)
        log(f"[{name}] {tag}/{sid} (k={K[sid]}) 시작")
        t0 = time.time()
        lod = remote_run(c, sid, SEED0 + 1000 * K[sid], "main")
        if lod and commit(tag, sid, lod, name, time.time() - t0):
            finish(t); fails = 0
        else:
            fails += 1
            log(f"[{name}] {tag}/{sid} 실패 (연속 {fails})")
            give_back(t, name)
            if fails >= 3:
                log(f"[{name}] 연속 3회 실패 — 퇴장"); return

# ── 실행 ───────────────────────────────────────────────────────────────────
if DRY:
    c = cells[0]; s = ids[-1]
    print(f"작업 {len(todo)}개 (칸 {[x['tag'] for x in cells]} × {len(ids)}장, 완료분 제외)")
    print(f"로컬 GPU {C['gpus']}, 원격 {'있음 (' + R['host'] + ')' if R else '없음'}")
    print(f"\n예: k={K[s]} 이미지의 로컬 명령\n  " + " ".join(shlex.quote(x) for x in
          [C["python"], C["script"]] + attack_args(c, SEED0 + 1000 * K[s]) +
          ["--sids_file", f"{STAGE}/ids/{s}.txt", "--out_dir", f"{STAGE}/gpu0/{c['tag']}"]))
    sys.exit(0)

log(f"=== {C['name']} [풀] 시작: 작업 {len(todo)}개, 로컬 GPU {C['gpus']}, 원격 {'O' if R else 'X'} ===")
for c in cells:
    os.makedirs(f"{OUT}/{c['tag']}", exist_ok=True)
    open(f"{OUT}/{c['tag']}/cmd.txt", "w").write(
        "# 이미지마다 --seed = %d + 1000*k (k = ids_file 내 위치)\n" % SEED0 +
        "CUDA_VISIBLE_DEVICES=<gpu> PYTHONNOUSERSITE=1 " + " ".join(shlex.quote(x) for x in
        [C["python"], C["script"]] + attack_args(c, -1)[:-2] +
        ["--sids_file", "<한 장>", "--src_img_dir", C["src_dir"], "--out_dir", "<stage>"]) + "\n")
th = [threading.Thread(target=local_worker, args=(g,), daemon=True) for g in C["gpus"]]
if R: th.append(threading.Thread(target=remote_worker, daemon=True))
for t in th: t.start()
for t in th: t.join()
allok = all(done(c["tag"], s) for c in cells for s in ids)
log(f"=== 종료: {'전체 완료' if allok else '일부 미완'} ===")
if allok:
    open(f"{OUT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
