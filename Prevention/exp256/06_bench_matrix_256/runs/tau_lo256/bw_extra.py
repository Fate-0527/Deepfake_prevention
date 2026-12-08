# -*- coding: utf-8 -*-
"""tau_lo256 — Blackwell 동시 실행 보조 러너.  사용: python bw_extra.py <N> [--dry]   (N = 러너 번호 1, 2, …)

run_pool.py(원격 워커 1개, 칸 목록 앞에서부터)는 그대로 두고, 같은 명령·같은 검증으로 남은 칸을 뒤에서부터 하나씩 돌린다.
- 근거(11-11 22:45 측정): 256 공격 하나는 Blackwell 300W 중 150~185W·GPU 35~70% 만 쓰고 파이썬 1코어(107%)에 묶인다.
  1024 는 하나로 전력 상한에 닿아 동시 실행 이득이 0 이었다(memory blackwell-power-cap) — 256 은 사정이 다르다.
- 칸 선택: 완료(png+json)·run_pool 이 시작한 칸(run.log '시작')·다른 보조 러너가 잡은 칸(로컬 mkdir 잠금)은 건너뛴다.
  run_pool 이 뒤늦게 같은 칸을 잡을 수는 있다(만나는 지점 1칸) — 먼저 끝난 쪽만 반입되고 나머지는 dup 으로 남는다.
- 원격 출력 폴더·id 파일은 러너마다 따로(out/x<N>, ids/x<N>_<sid>.txt) — run_pool 의 rm -f·echo 와 겹치지 않게.
- 검증: json args 를 config 와 대조(run_pool.verify 와 같은 규칙, seed = 17730 = k 0). 어긋나면 반입하지 않는다.
- 반입: 이미 있으면 덮어쓰지 않는다(dup_kept_existing). png → json 순서 원자적 rename. provenance.tsv 에 worker=bwx<N>.
- 남의 연산 작업(명령줄에 exp256_assist 없음)이 Blackwell 에 있으면 10분 뒤 다시 본다(run_pool 과 같은 게이트).
- 모든 칸이 끝나면 out/main/DONE 을 남긴다(run_pool 이 먼저 끝나 감시자 재시작을 기다리는 중일 수 있다).
"""
import os, sys, json, time, shlex, shutil, subprocess, hashlib

N = int(sys.argv[1]); DRY = "--dry" in sys.argv
E = "/data2/deepfake/exp256"; R = f"{E}/runs/tau_lo256"
C = json.load(open(f"{R}/config.json"))
RM = C["remote"]; RD = RM["root"]
OUT = f"{C['out_root']}/main"; STAGE = f"{C['out_root']}/.stage_main"
NAME = f"bwx{N}"
CLAIM = f"{STAGE}/xclaim"; os.makedirs(CLAIM, exist_ok=True)
ids = [l.strip() for l in open(C["ids_file"]) if l.strip()]
assert ids == ["img00000025"], ids
SID = ids[0]; SEED = C["common"]["seed"]            # 목록 위치 k = 0 → run_pool 의 SEED0 + 1000·0 과 같다
cells = [dict(C["common"], **c) for c in C["cells"]]
CTRL = ("tag", "intent")
LOG, PROV = f"{OUT}/run_extra.log", f"{OUT}/provenance.tsv"

def log(m):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] [{NAME}] {m}"
    print(line, flush=True)
    if not DRY: open(LOG, "a").write(line + "\n")
def done(tag): return os.path.exists(f"{OUT}/{tag}/{SID}.png") and os.path.exists(f"{OUT}/{tag}/{SID}.json")
def pool_started(tag):
    return os.path.exists(f"{OUT}/run.log") and f"] [bw] {tag}/{SID} (k=0) 시작" in open(f"{OUT}/run.log").read()
def claimed(tag): return os.path.isdir(f"{CLAIM}/{tag}")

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

def cmd_for(c):
    one, rod = f"{RD}/ids/x{N}_{SID}.txt", f"{RD}/out/x{N}/{c['tag']}"
    args = [RM["python"], f"{RD}/attack_cw_unbounded.py"] + attack_args(c, SEED) + [
            "--sids_file", one, "--mapping_path", one, "--src_img_dir", f"{RD}/src",
            "--out_dir", rod, "--gpu", "0", "--irse_ckpt", f"{RM['weights']}/irse101.tar",
            "--r50_onnx", f"{RM['weights']}/arcface_w600k_r50.onnx", "--antelope_root", RM["antelope_root"]]
    return one, rod, (f"mkdir -p {RD}/ids {rod} && echo {SID} > {one} && rm -f {rod}/{SID}.png {rod}/{SID}.json && "
                      f"CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 " + " ".join(shlex.quote(a) for a in args)
                      + f" >> {rod}/{SID}.log 2>&1")

def run_one(c):
    one, rod, cmd = cmd_for(c)
    ssh(cmd)
    lod = f"{STAGE}/{NAME}/{c['tag']}"; os.makedirs(lod, exist_ok=True)
    for ext in ("png", "json", "log"):
        if os.path.exists(f"{lod}/{SID}.{ext}"): os.remove(f"{lod}/{SID}.{ext}")
        rsync(f"{RM['host']}:{rod}/{SID}.{ext}", f"{lod}/")
    return lod if os.path.exists(f"{lod}/{SID}.png") and os.path.exists(f"{lod}/{SID}.json") else None

def commit(c, lod, sec):
    tag = c["tag"]; js = json.load(open(f"{lod}/{SID}.json"))
    bad = verify(js, c, SEED)
    if bad:
        log(f"{tag}/{SID} 설정 불일치 — 반입 거부: {bad}"); return False
    os.makedirs(f"{OUT}/{tag}", exist_ok=True)
    if done(tag):
        res = "dup_kept_existing"
    else:
        for ext in ("png", "json"):                  # json 을 마지막에
            tmp = f"{OUT}/{tag}/.{SID}.{ext}.{NAME}"
            shutil.copy2(f"{lod}/{SID}.{ext}", tmp); os.rename(tmp, f"{OUT}/{tag}/{SID}.{ext}")
        res = "ok"
    open(PROV, "a").write(f"{time.strftime('%m-%d %H:%M')}\t{NAME}\t{tag}\t{SID}\t0\t{sec:.0f}\t{js['L2']:.4f}\t"
                          f"{js['Linf']:.0f}\t{js['viol']:.4f}\t{js['s_vae']:.4f}\t{js['s_id']:.4f}\t{res}\n")
    log(f"{tag}/{SID} 완료 {sec:.0f}s  L2 {js['L2']:.3f} L∞ {js['Linf']:.0f} viol {js['viol']:.3f}  "
        f"s_vae {js['s_vae']:.3f} s_id {js['s_id']:.3f}  -> {res}")
    return True

def todo():
    return [c for c in reversed(cells) if not done(c["tag"]) and not pool_started(c["tag"]) and not claimed(c["tag"])]

if DRY:
    t = todo()
    print(f"[{NAME}] 남은 칸(뒤에서부터) {len(t)}개: {[c['tag'] for c in t]}")
    if t: print("예:", cmd_for(t[0])[2][:600])
    sys.exit(0)

lm = hashlib.md5(open(C["script"], "rb").read()).hexdigest()
rm = ssh(f"md5sum {RD}/attack_cw_unbounded.py | cut -d' ' -f1", timeout=60).stdout.strip()
if lm != rm: log(f"원격 스크립트 md5 불일치 {rm} ≠ {lm} — 중단"); sys.exit(1)
log(f"=== 시작 (PID {os.getpid()}), 원격 스크립트 md5 일치 ===")
fails = 0
while True:
    t = todo()
    if not t: break
    if not remote_free():
        log("Blackwell 에 남의 작업 있음 — 10분 뒤 재확인"); time.sleep(600); continue
    c = t[0]
    try: os.mkdir(f"{CLAIM}/{c['tag']}")
    except FileExistsError: continue
    if done(c["tag"]) or pool_started(c["tag"]):     # 잠그는 사이 run_pool 이 시작했으면 양보
        os.rmdir(f"{CLAIM}/{c['tag']}"); continue
    log(f"{c['tag']}/{SID} 시작"); t0 = time.time()
    lod = run_one(c)
    if lod and commit(c, lod, time.time() - t0):
        fails = 0
    else:
        fails += 1; os.rmdir(f"{CLAIM}/{c['tag']}")
        log(f"{c['tag']}/{SID} 실패 (연속 {fails}) — 잠금 해제")
        if fails >= 2: log("연속 2회 실패 — 퇴장"); sys.exit(1)
if all(done(c["tag"]) for c in cells) and not os.path.exists(f"{OUT}/DONE"):
    open(f"{OUT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + f"  ({NAME})\n")
    log("모든 칸 완료 — DONE 기록")
log("=== 종료 ===")
