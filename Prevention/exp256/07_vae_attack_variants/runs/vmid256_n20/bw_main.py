# -*- coding: utf-8 -*-
"""vmid256_n20 — Blackwell 공격 러너(20장 × 8칸 = 160, 동시 3개 풀, 장 우선 순서).  사용: python bw_main.py [--dry]
[vmid256_p1/bw_pilot.py 복사본. 바뀐 것: 런 경로, 시작 전 파일럿 공격 DONE 대기 + 파일럿 img00000025 8칸 반입(args·시드 대조),
 작업 순서 = 장 우선(아침에 8칸 모두 일부 장이 나오게), FNR 재현 대조 제거(파일럿이 함),
 양보: 다른 런의 후속 체인이 Blackwell 을 기다리면(after_*.log 마지막 줄이 7분 안의 "Blackwell 사용 중") 그 체인이 "DiT 끝" 을 남길 때까지
 새 공격을 시작하지 않는다(최대 90분). 그 체인들은 Blackwell 프로세스 0개일 때만 DiT 를 시작하므로, 양보가 없으면 본실험 내내 막힌다.]
[vmid256_p1 설명] Blackwell 공격 러너(1장 × 8칸, 동시 3개 풀).
[fxid256_n6/bw_pilot.py 복사본. 바뀐 것: 런 경로, fxvo256_n6 대기 제거,
 게이트 = 남의 작업 유무가 아니라 원격 빈 메모리 ≥ MINFREE(12000 MiB) — 11-17 사용자 지시 "공간 남으면 로컬이든 blackwell이든 중복으로",
 끝에 FNR(=fxid256_n6 FI040 과 같은 설정·시드) 재현 대조를 run.log 에 남긴다(DONE 은 막지 않음).]
[fxid256_n6 이전 설명: fxvo256_n6/bw_pilot.py 복사본 — 경로 + 시작 전 fxvo256_n6 DiT(klein·qwen2511) 종료 대기]
[fluxvae256_v035i005/bw_pilot.py 복사본. 바뀐 것: 런 경로, nomask 대기 제거, 작업마다 스레드 대신 동시 3개 작업자 풀
 (256 은 3개 동시가 기본 — memory blackwell-power-cap), 작업 시작마다 남의 작업 확인.]
[nomask256_v035i005/bw_pilot.py 복사본. 바뀐 것: 런 경로, 원격 스크립트 attack_cw_vaesel.py, 동등성 단계 없음(새 인코더라 기준 없음),
 시작 전에 nomask256 후속 체인의 DiT 스왑이 끝나기를 기다린다(Blackwell 을 먼저 잡은 쪽 우선).]

t5_v035i005/bw_extra.py 를 고친 복사본. run_pool 을 쓰지 않는다(1장 2칸이라 동등성 검증 실행을 따로 두면 시간이 2배).
대신 대조 칸 M(마스크, 기존 방식)을 N(마스크 해제)과 동시에 돌리고, M 을 tau_lo256 결과(같은 시드)와 대조해 동등성을 판정한다.
- 명령은 config.json 에서만 만든다(attack_args·verify 는 run_pool 과 같다). 시드 = 17730 + 1000·k (k=0).
- 원격 준비: 스크립트(attack_cw_nomask.py)·소스 1장·가중치 md5 확인. 남의 연산 작업(명령줄에 exp256_assist 없음)이 있으면 10분 뒤 재확인.
- 반입: json args 를 config 와 대조, 이미 있으면 덮어쓰지 않는다. png → json 순서 원자적 rename.
- 두 칸 모두 반입되면 out/main/DONE. 동등성(M vs 기준 L2 상대차 ≤ 5%, viol 0)은 run.log 에 판정만 남기고 DONE 을 막지 않는다
  (불통과면 보고에 그대로 적는다 — 그리드 비교 자체는 같은 런 안이라 유효).
"""
import os, sys, json, time, shlex, shutil, subprocess, hashlib, threading

DRY = "--dry" in sys.argv
E = "/data2/deepfake/exp256"; R = f"{E}/runs/vmid256_n20"
C = json.load(open(f"{R}/config.json"))
RM = C["remote"]; RD = RM["root"]
OUT = f"{C['out_root']}/main"; STAGE = f"{C['out_root']}/.stage_main"; PILOT = f"{C['out_root']}/pilot"
os.makedirs(OUT, exist_ok=True); os.makedirs(STAGE, exist_ok=True)
ids = [l.strip() for l in open(C["ids_file"]) if l.strip()]
K = {s: k for k, s in enumerate(ids)}
SEED0 = C["common"]["seed"]
cells = [dict(C["common"], **c) for c in C["cells"]]
CTRL = ("tag", "intent")
LOG, PROV = f"{OUT}/run.log", f"{OUT}/provenance.tsv"
RSCRIPT = f"{RD}/attack_cw_vaesel.py"
lock = threading.Lock()

def log(m):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    if not DRY:
        with lock: open(LOG, "a").write(line + "\n")
def done(tag, sid): return os.path.exists(f"{OUT}/{tag}/{sid}.png") and os.path.exists(f"{OUT}/{tag}/{sid}.json")

def attack_args(c, seed):                            # run_pool.attack_args 와 같다
    a = []
    for k, v in c.items():
        if k in CTRL or k == "seed": continue
        if isinstance(v, bool):
            if v: a.append(f"--{k}")
        else:
            a += [f"--{k}", str(v)]
    return a + ["--seed", str(seed)]

def verify(js, c, seed):                             # run_pool.verify 와 같다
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

def ssh(cmd, timeout=None):
    return subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=60",
                           "-p", RM["port"], RM["host"], cmd], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL)
def rsync(src, dst, extra=()):
    return subprocess.run(["rsync", "-a", *extra, "-e", f"ssh -p {RM['port']}", src, dst], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL).returncode
def remote_free():                                   # run_pool.remote_free 와 같다
    r = ssh("for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do "
            "tr '\\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q exp256_assist || echo other; done | wc -l", timeout=90)
    try: return r.returncode == 0 and int(r.stdout.strip()) == 0
    except ValueError: return False

MINFREE = 12000                                      # MiB — 공격 1개 실측 ~3.4 GB(irs256_p1), 여유 포함
def remote_mem_ok():                                 # 11-17 사용자 지시: 남의 작업과 겹쳐도 빈 메모리만 충분하면 투입
    r = ssh("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0", timeout=90)
    try: return r.returncode == 0 and int(r.stdout.strip()) >= MINFREE
    except ValueError: return False

def remote_setup():                                # run_pool.remote_setup 과 같은 확인(스크립트 이름만 다름)
    RW = RM["weights"]
    ssh(f"mkdir -p {RD}/src {RD}/ids {RD}/out")
    rsync(C["script"], f"{RM['host']}:{RSCRIPT}")
    for s in ids: rsync(f"{C['src_dir']}/{s}.png", f"{RM['host']}:{RD}/src/")
    want = [hashlib.md5(open(C["script"], "rb").read()).hexdigest(),
            "b336459adfcf9541a7f762ea46962479", "3f35d5cf27e6adff446edaab8b473d0e"]
    got = ssh(f"md5sum {RSCRIPT} {RW}/irse101.tar {RW}/arcface_w600k_r50.onnx | cut -d' ' -f1; ls {RD}/src | wc -l").stdout.split()
    ok = got[:3] == want and len(got) > 3 and int(got[3]) == len(ids)
    log(f"원격 준비 {'완료' if ok else '실패'} (md5 {'일치' if got[:3] == want else '불일치 ' + str(got[:3])}, 소스 {got[3] if len(got) > 3 else '?'}장)")
    return ok

def cmd_for(c, sid):
    seed = SEED0 + 1000 * K[sid]
    one, rod = f"{RD}/ids/{c['tag']}_{sid}.txt", f"{RD}/out/{c['tag']}"
    args = [RM["python"], RSCRIPT] + attack_args(c, seed) + [
            "--sids_file", one, "--mapping_path", one, "--src_img_dir", f"{RD}/src",
            "--out_dir", rod, "--gpu", "0", "--irse_ckpt", f"{RM['weights']}/irse101.tar",
            "--r50_onnx", f"{RM['weights']}/arcface_w600k_r50.onnx", "--antelope_root", RM["antelope_root"]]
    return seed, rod, (f"mkdir -p {RD}/ids {rod} && echo {sid} > {one} && rm -f {rod}/{sid}.png {rod}/{sid}.json && "
                       f"CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 " + " ".join(shlex.quote(a) for a in args)
                       + f" >> {rod}/{sid}.log 2>&1")

def commit(c, sid, lod, sec):
    tag = c["tag"]; js = json.load(open(f"{lod}/{sid}.json"))
    bad = verify(js, c, SEED0 + 1000 * K[sid])
    if bad: log(f"{tag}/{sid} 설정 불일치 — 반입 거부: {bad}"); return False
    os.makedirs(f"{OUT}/{tag}", exist_ok=True)
    if done(tag, sid): res = "dup_kept_existing"
    else:
        for ext in ("png", "json"):
            tmp = f"{OUT}/{tag}/.{sid}.{ext}.tmp"
            shutil.copy2(f"{lod}/{sid}.{ext}", tmp); os.rename(tmp, f"{OUT}/{tag}/{sid}.{ext}")
        res = "ok"
    with lock:
        open(PROV, "a").write(f"{time.strftime('%m-%d %H:%M')}\tbw\t{tag}\t{sid}\t{K[sid]}\t{sec:.0f}\t{js['L2']:.4f}\t"
                              f"{js['Linf']:.0f}\t{js['viol']:.4f}\t{js['s_vae']:.4f}\t{js['s_id']:.4f}\t{res}\n")
    log(f"{tag}/{sid} 완료 {sec:.0f}s  L2 {js['L2']:.3f} L∞ {js['Linf']:.0f} PSNR {js.get('PSNR', float('nan')):.2f} "
        f"viol {js['viol']:.4f}  s_vae {js['s_vae']:.3f} s_id {js['s_id']:.3f}  c {js.get('c')}  -> {res}")
    return True

def run_one(c, sid):
    t0 = time.time(); seed, rod, cmd = cmd_for(c, sid)
    log(f"{c['tag']}/{sid} 시작 (seed {seed})")
    ssh(cmd)
    lod = f"{STAGE}/{c['tag']}"; os.makedirs(lod, exist_ok=True)
    for ext in ("png", "json", "log"):
        if os.path.exists(f"{lod}/{sid}.{ext}"): os.remove(f"{lod}/{sid}.{ext}")
        rsync(f"{RM['host']}:{rod}/{sid}.{ext}", f"{lod}/")
    if os.path.exists(f"{lod}/{sid}.png") and os.path.exists(f"{lod}/{sid}.json"):
        commit(c, sid, lod, time.time() - t0)
    else:
        log(f"{c['tag']}/{sid} 실패 — 원격 출력 없음 (로그 {lod}/{sid}.log)")

# ── 파일럿(vmid256_p1) 공격 DONE 대기 + img00000025 8칸 반입 ────────────────────────────
PR = C["pilot"]["run"]; PO = f"{PR}/out/main"
def import_pilot():
    n = 0
    for c in cells:
        for sid in [l.strip() for l in open(C["pilot"]["ids_file"]) if l.strip()]:
            if done(c["tag"], sid): continue
            src = f"{PO}/{c['tag']}/{sid}"
            if not (os.path.exists(src + ".png") and os.path.exists(src + ".json")): log(f"파일럿 출력 없음 {src} — 여기서 새로 돌린다"); continue
            js = json.load(open(src + ".json")); bad = verify(js, c, SEED0 + 1000 * K[sid])
            if bad: log(f"파일럿 {c['tag']}/{sid} 설정 불일치 — 반입 거부, 새로 돌린다: {bad}"); continue
            os.makedirs(f"{OUT}/{c['tag']}", exist_ok=True)
            for ext in ("png", "json"):
                tmp = f"{OUT}/{c['tag']}/.{sid}.{ext}.tmp"; shutil.copy2(f"{src}.{ext}", tmp); os.rename(tmp, f"{OUT}/{c['tag']}/{sid}.{ext}")
            with lock:
                open(PROV, "a").write(f"{time.strftime('%m-%d %H:%M')}\tpilot_copy\t{c['tag']}\t{sid}\t{K[sid]}\t0\t{js['L2']:.4f}\t"
                                      f"{js['Linf']:.0f}\t{js['viol']:.4f}\t{js['s_vae']:.4f}\t{js['s_id']:.4f}\t{src}.png\n")
            n += 1
    return n

# ── 양보: 다른 런의 후속 체인이 Blackwell 을 기다리는 중인가 ─────────────────────────────
import glob, re
YIELD = {}                                           # 런 → (양보 시작 시각 | None=끝남, 로그 경로)
ylock = threading.Lock()                             # log() 가 lock 을 쓰므로 따로 둔다(재진입 교착 방지)
YIELD_MAX = 5400                                     # 90분
def _last_line(p):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 4096))
            ls = [l for l in f.read().decode("utf-8", "ignore").splitlines() if l.strip()]
        return ls[-1] if ls else ""
    except Exception: return ""
def _ts(line):
    m = re.match(r"\[(\d\d-\d\d \d\d:\d\d:\d\d)\]", line)
    return time.mktime(time.strptime(f"{time.strftime('%Y')}-{m.group(1)}", "%Y-%m-%d %H:%M:%S")) if m else None
def _dit_done_since(p, t0):
    try:
        for l in open(p, encoding="utf-8", errors="ignore"):
            if "DiT 끝" in l:
                t = _ts(l)
                if t is not None and t >= t0 - 60: return True
    except Exception: pass
    return False
def yield_to():
    """양보할 런 이름(없으면 None). 기다리는 체인을 새로 발견하면 양보 모드에 넣고, 그 체인이 'DiT 끝' 을 남기면(또는 90분) 푼다."""
    now = time.time()
    with ylock:
        for lg in glob.glob(f"{E}/runs/*/logs/after_*.log"):
            run = lg.split("/runs/")[1].split("/")[0]
            if run.startswith("vmid256_") or run in YIELD: continue
            if now - os.path.getmtime(lg) > 600: continue
            last = _last_line(lg); t = _ts(last)
            if "Blackwell 사용 중" in last and t is not None and now - t <= 420:
                YIELD[run] = (now, lg); log(f"양보 시작: {run} 의 후속 체인이 Blackwell 을 기다림 — 그 체인의 'DiT 끝' 까지 새 공격 보류(최대 90분)")
        for run, (t0, lg) in list(YIELD.items()):
            if t0 is None: continue
            if _dit_done_since(lg, t0):
                log(f"양보 끝: {run} DiT 끝"); YIELD[run] = (None, lg)
            elif now - t0 > YIELD_MAX:
                log(f"양보 끝: {run} 90분 넘음 — 다시 진행(그 체인은 다른 이유로 막힌 듯)"); YIELD[run] = (None, lg)
        act = [r for r, (t0, _) in YIELD.items() if t0 is not None]
    return act[0] if act else None

todo = [(c, s) for s in ids for c in cells if not done(c["tag"], s)]
if DRY:
    for c, s in todo: print(cmd_for(c, s)[2], "\n")
    sys.exit(0)

open(f"{OUT}/launcher.pid", "w").write(str(os.getpid()))
log(f"=== {C['name']} 공격 러너 시작 (PID {os.getpid()}) — 파일럿 공격 DONE 대기 ===")
while not os.path.exists(f"{PO}/DONE"):
    pp = open(f"{PO}/launcher.pid").read().strip() if os.path.exists(f"{PO}/launcher.pid") else ""
    if pp and not os.path.exists(f"/proc/{pp}"):
        time.sleep(30)
        if not os.path.exists(f"{PO}/DONE"): log("파일럿 공격 러너가 DONE 없이 끝남 — 중단(파일럿 확인 필요)"); sys.exit(1)
    time.sleep(120)
log(f"파일럿 공격 DONE — img00000025 8칸 반입 {import_pilot()}개")
todo = [(c, s) for s in ids for c in cells if not done(c["tag"], s)]
log(f"작업 {len(todo)}개 (20장 × 8칸 − 반입분), 장 우선 순서")
if not remote_setup(): log("원격 준비 실패 — 중단"); sys.exit(1)
import queue
Q = queue.Queue()
for t in todo: Q.put(t)
TRIES = {}; tlock = threading.Lock()
def worker(n):
    while True:
        try: c, s = Q.get_nowait()
        except queue.Empty: return
        while True:
            y = yield_to()
            if y: time.sleep(60); continue
            if not remote_mem_ok():
                log(f"[w{n}] Blackwell 빈 메모리 < {MINFREE} MiB — 2분 뒤 재확인"); time.sleep(120); continue
            break
        run_one(c, s)
        if not done(c["tag"], s):
            with tlock:
                k = (c["tag"], s); TRIES[k] = TRIES.get(k, 0) + 1; nt = TRIES[k]
            if nt < 3: log(f"[w{n}] {c['tag']}/{s} 실패 #{nt} — 큐 뒤에 다시 넣음"); Q.put((c, s))
            else: log(f"[w{n}] {c['tag']}/{s} 실패 #{nt} — 포기")
th = [threading.Thread(target=worker, args=(n,)) for n in range(3)]
for t in th: t.start(); time.sleep(20)
for t in th: t.join()

# 재현 대조는 파일럿(vmid256_p1 run.log)이 했다.
if all(done(c["tag"], s) for c in cells for s in ids):
    open(f"{OUT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    log("=== 전 칸 반입 완료 — DONE ===")
else:
    log("=== 일부 칸 미완 — DONE 없음 ===")
