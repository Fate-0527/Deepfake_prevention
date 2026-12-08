# -*- coding: utf-8 -*-
"""t5_v035i005 — Blackwell 동시 실행 보조 러너.  사용: python bw_extra.py <N> [--dry]   (N = 러너 번호 1, 2, …)

tau_lo256/bw_extra.py 를 여러 장으로 일반화한 복사본. run_pool.py(원격 워커 1개, 목록 앞에서부터)는 그대로 두고,
같은 명령·같은 검증으로 남은 (칸, 장)을 뒤에서부터 하나씩 돌린다.
- 근거(11-11 22:45 측정): 256 공격 하나는 Blackwell 300W 중 150~185W 만 쓰고 파이썬 1코어에 묶인다 → 3개 동시가 약 1.8배.
- 시작 조건: run_pool 의 원격 동등성 검증이 '통과'로 기록된 뒤에만 돈다('불통과'·실패 기록이면 바로 퇴장).
- 선택: 완료(png+json)·run_pool 이 시작한 것(run.log '[bw] <칸>/<장> (k=..) 시작')·다른 보조 러너가 잡은 것(mkdir 잠금)은 건너뛴다.
- 시드: 장마다 7730 + 1000·k (k = ids_main 위치) — run_pool 과 같은 식. json args 를 config 와 대조해 어긋나면 반입하지 않는다.
- 원격 출력 폴더·id 파일은 러너마다 따로(out/x<N>, ids/x<N>_<sid>.txt).
- 반입: 이미 있으면 덮어쓰지 않는다(dup_kept_existing). png → json 순서 원자적 rename. provenance.tsv 에 worker=bwx<N>.
- 남의 연산 작업(명령줄에 exp256_assist 없음)이 Blackwell 에 있으면 10분 뒤 다시 본다(run_pool 과 같은 게이트).
- 모든 (칸, 장)이 끝나면 out/main/DONE 을 남긴다.
"""
import os, sys, json, time, shlex, shutil, subprocess, hashlib

N = int(sys.argv[1]); DRY = "--dry" in sys.argv
E = "/data2/deepfake/exp256"; R = f"{E}/runs/t5_v035i005"
C = json.load(open(f"{R}/config.json"))
RM = C["remote"]; RD = RM["root"]
OUT = f"{C['out_root']}/main"; STAGE = f"{C['out_root']}/.stage_main"
NAME = f"bwx{N}"
CLAIM = f"{STAGE}/xclaim"; os.makedirs(CLAIM, exist_ok=True)
ids = [l.strip() for l in open(C["ids_file"]) if l.strip()]
K = {s: k for k, s in enumerate(ids)}
SEED0 = C["common"]["seed"]
cells = [dict(C["common"], **c) for c in C["cells"]]
CTRL = ("tag", "intent")
LOG, PROV, RUNLOG = f"{OUT}/run_extra.log", f"{OUT}/provenance.tsv", f"{OUT}/run.log"

def log(m):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] [{NAME}] {m}"
    print(line, flush=True)
    if not DRY: open(LOG, "a").write(line + "\n")
def runlog(): return open(RUNLOG).read() if os.path.exists(RUNLOG) else ""
def done(tag, sid): return os.path.exists(f"{OUT}/{tag}/{sid}.png") and os.path.exists(f"{OUT}/{tag}/{sid}.json")
def pool_started(tag, sid): return f"] [bw] {tag}/{sid} (k={K[sid]}) 시작" in runlog()
def claimed(tag, sid): return os.path.isdir(f"{CLAIM}/{tag}__{sid}")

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
def rsync(src, dst):
    return subprocess.run(["rsync", "-a", "-e", f"ssh -p {RM['port']}", src, dst], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL).returncode
def remote_free():                                   # run_pool.remote_free 와 같다
    r = ssh("for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do "
            "tr '\\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q exp256_assist || echo other; done | wc -l", timeout=90)
    try: return r.returncode == 0 and int(r.stdout.strip()) == 0
    except ValueError: return False

def cmd_for(c, sid):
    seed = SEED0 + 1000 * K[sid]
    one, rod = f"{RD}/ids/x{N}_{sid}.txt", f"{RD}/out/x{N}/{c['tag']}"
    args = [RM["python"], f"{RD}/attack_cw_unbounded.py"] + attack_args(c, seed) + [
            "--sids_file", one, "--mapping_path", one, "--src_img_dir", f"{RD}/src",
            "--out_dir", rod, "--gpu", "0", "--irse_ckpt", f"{RM['weights']}/irse101.tar",
            "--r50_onnx", f"{RM['weights']}/arcface_w600k_r50.onnx", "--antelope_root", RM["antelope_root"]]
    return seed, rod, (f"mkdir -p {RD}/ids {rod} && echo {sid} > {one} && rm -f {rod}/{sid}.png {rod}/{sid}.json && "
                       f"CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 " + " ".join(shlex.quote(a) for a in args)
                       + f" >> {rod}/{sid}.log 2>&1")

def run_one(c, sid):
    seed, rod, cmd = cmd_for(c, sid)
    ssh(cmd)
    lod = f"{STAGE}/{NAME}/{c['tag']}"; os.makedirs(lod, exist_ok=True)
    for ext in ("png", "json", "log"):
        if os.path.exists(f"{lod}/{sid}.{ext}"): os.remove(f"{lod}/{sid}.{ext}")
        rsync(f"{RM['host']}:{rod}/{sid}.{ext}", f"{lod}/")
    return lod if os.path.exists(f"{lod}/{sid}.png") and os.path.exists(f"{lod}/{sid}.json") else None

def commit(c, sid, lod, sec):
    tag = c["tag"]; js = json.load(open(f"{lod}/{sid}.json"))
    bad = verify(js, c, SEED0 + 1000 * K[sid])
    if bad:
        log(f"{tag}/{sid} 설정 불일치 — 반입 거부: {bad}"); return False
    os.makedirs(f"{OUT}/{tag}", exist_ok=True)
    if done(tag, sid):
        res = "dup_kept_existing"
    else:
        for ext in ("png", "json"):                  # json 을 마지막에
            tmp = f"{OUT}/{tag}/.{sid}.{ext}.{NAME}"
            shutil.copy2(f"{lod}/{sid}.{ext}", tmp); os.rename(tmp, f"{OUT}/{tag}/{sid}.{ext}")
        res = "ok"
    open(PROV, "a").write(f"{time.strftime('%m-%d %H:%M')}\t{NAME}\t{tag}\t{sid}\t{K[sid]}\t{sec:.0f}\t{js['L2']:.4f}\t"
                          f"{js['Linf']:.0f}\t{js['viol']:.4f}\t{js['s_vae']:.4f}\t{js['s_id']:.4f}\t{res}\n")
    log(f"{tag}/{sid} (k={K[sid]}) 완료 {sec:.0f}s  L2 {js['L2']:.3f} L∞ {js['Linf']:.0f} viol {js['viol']:.3f}  "
        f"s_vae {js['s_vae']:.3f} s_id {js['s_id']:.3f}  -> {res}")
    return True

def todo():
    return [(c, s) for c in reversed(cells) for s in reversed(ids)
            if not done(c["tag"], s) and not pool_started(c["tag"], s) and not claimed(c["tag"], s)]

if DRY:
    t = todo()
    print(f"[{NAME}] 남은 (칸, 장) 뒤에서부터 {len(t)}개: {[(c['tag'], s) for c, s in t][:6]} …")
    if t: print("예:", cmd_for(*t[0])[2][:700])
    sys.exit(0)

# ── 시작 조건: run_pool 원격 동등성 통과 ──────────────────────────────────
log(f"=== 대기 (PID {os.getpid()}) — run_pool 원격 동등성 '통과' 기록을 기다림 ===")
while True:
    L = runlog()
    if "[bw] 동등성:" in L and "-> 통과" in L: break
    if any(x in L for x in ("-> 불통과", "원격 준비 실패", "동등성 검증 실행 실패", "동등성 기준(파일럿 출력) 없음", "원격 워커 퇴장")):
        log("run_pool 원격 준비/동등성 실패 기록 — 시작하지 않고 퇴장"); sys.exit(1)
    time.sleep(30)

lm = hashlib.md5(open(C["script"], "rb").read()).hexdigest()
rm = ssh(f"md5sum {RD}/attack_cw_unbounded.py | cut -d' ' -f1", timeout=60).stdout.strip()
if lm != rm: log(f"원격 스크립트 md5 불일치 {rm} ≠ {lm} — 중단"); sys.exit(1)
log(f"=== 시작, 원격 스크립트 md5 일치 ===")
fails = 0
while True:
    t = todo()
    if not t: break
    if not remote_free():
        log("Blackwell 에 남의 작업 있음 — 10분 뒤 재확인"); time.sleep(600); continue
    c, sid = t[0]; tag = c["tag"]
    try: os.mkdir(f"{CLAIM}/{tag}__{sid}")
    except FileExistsError: continue
    if done(tag, sid) or pool_started(tag, sid):     # 잠그는 사이 run_pool 이 시작했으면 양보
        os.rmdir(f"{CLAIM}/{tag}__{sid}"); continue
    log(f"{tag}/{sid} (k={K[sid]}) 시작"); t0 = time.time()
    lod = run_one(c, sid)
    if lod and commit(c, sid, lod, time.time() - t0):
        fails = 0
    else:
        fails += 1; os.rmdir(f"{CLAIM}/{tag}__{sid}")
        log(f"{tag}/{sid} 실패 (연속 {fails}) — 잠금 해제")
        if fails >= 2: log("연속 2회 실패 — 퇴장"); sys.exit(1)
if all(done(c["tag"], s) for c in cells for s in ids) and not os.path.exists(f"{OUT}/DONE"):
    open(f"{OUT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + f"  ({NAME})\n")
    log("모든 (칸, 장) 완료 — DONE 기록")
log("=== 종료 ===")
