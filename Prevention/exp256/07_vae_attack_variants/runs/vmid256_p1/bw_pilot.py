# -*- coding: utf-8 -*-
"""vmid256_p1 — Blackwell 공격 러너(1장 × 8칸, 동시 3개 풀).  사용: python bw_pilot.py [--dry]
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
E = "/data2/deepfake/exp256"; R = f"{E}/runs/vmid256_p1"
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

todo = [(c, s) for c in cells for s in ids if not done(c["tag"], s)]
if DRY:
    for c, s in todo: print(cmd_for(c, s)[2], "\n")
    sys.exit(0)

open(f"{OUT}/launcher.pid", "w").write(str(os.getpid()))
log(f"=== {C['name']} 공격 러너 시작 (PID {os.getpid()}) — 작업 {len(todo)}개 ===")
if not remote_setup(): log("원격 준비 실패 — 중단"); sys.exit(1)
import queue
Q = queue.Queue()
for t in todo: Q.put(t)
def worker(n):
    while True:
        try: c, s = Q.get_nowait()
        except queue.Empty: return
        while not remote_mem_ok():
            log(f"[w{n}] Blackwell 빈 메모리 < {MINFREE} MiB — 2분 뒤 재확인"); time.sleep(120)
        run_one(c, s)
th = [threading.Thread(target=worker, args=(n,)) for n in range(3)]
for t in th: t.start(); time.sleep(20)
for t in th: t.join()

# 재현 대조: FNR 은 fxid256_n6 FI040 과 같은 스크립트(md5 동일)·설정·시드 → L2 상대차 ≤ l2_tol 이면 통과(DONE 은 막지 않는다).
try:
    a = json.load(open(f"{OUT}/FNR/img00000025.json")); b = json.load(open(f"{E}/runs/fxid256_n6/out/main/FI040/img00000025.json"))
    rel = abs(a["L2"] - b["L2"]) / b["L2"]
    log(f"재현(FNR vs fxid256_n6 FI040, img00000025): L2 {a['L2']:.4f} / {b['L2']:.4f} (상대차 {100*rel:.2f}%), "
        f"s_vae {a['s_vae']:.4f}/{b['s_vae']:.4f}, s_id {a['s_id']:.4f}/{b['s_id']:.4f} -> {'통과' if rel <= RM.get('l2_tol', 0.05) else '불통과'}")
except Exception as ex:
    log(f"재현 대조 못 함: {ex!r}")
if all(done(c["tag"], s) for c in cells for s in ids):
    open(f"{OUT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    log("=== 전 칸 반입 완료 — DONE ===")
else:
    log("=== 일부 칸 미완 — DONE 없음 ===")
