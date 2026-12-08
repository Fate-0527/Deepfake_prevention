# -*- coding: utf-8 -*-
"""config 의 칸들을 GPU 에 나눠 실행한다.   사용: python run_cells.py <config.json> pilot|main

- 명령줄은 config 한 곳에서만 만든다 (설정값이 두 군데 존재하지 않게 — A1)
- 칸마다 실제로 실행한 명령을 cmd.txt 로 남긴다
- 재개: 칸의 모든 이미지가 png+json 을 가지면 건너뛴다 (공격 스크립트도 이미지 단위로 건너뜀)
- 실패한 칸은 2회까지 재시도
- 끝나면 <out_root>/<mode>/DONE 표식을 남긴다 (후속 작업은 이 표식으로만 건다 — E3)
"""
import os, sys, json, time, shlex, threading, subprocess

cfg_path, mode = sys.argv[1], sys.argv[2]
assert mode in ("pilot", "main")
C = json.load(open(cfg_path))
OUT = f"{C['out_root']}/{mode}"
if "--dry" not in sys.argv:
    os.makedirs(OUT, exist_ok=True)

cells = [dict(C["common"], **c) for c in C["cells"]]
if mode == "pilot":
    keep = set(C["pilot"]["cells"])
    cells = [dict(c, **C["pilot"].get("override", {})) for c in cells if c["tag"] in keep]
ids_file = C["pilot"]["ids_file"] if mode == "pilot" else C["ids_file"]
ids = [l.strip() for l in open(ids_file) if l.strip()]
gpus = C["gpus"][:max(1, min(len(C["gpus"]), len(cells)))]   # 칸 수만큼만 GPU 사용

def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(f"{OUT}/run.log", "a") as f: f.write(line + "\n")

def build_cmd(c, out_dir):
    cmd = [C["python"], C["script"]]
    for k, v in c.items():
        if k in ("tag", "intent"): continue           # 제어 키는 명령줄로 보내지 않는다
        if isinstance(v, bool):
            if v: cmd.append(f"--{k}")
        else:
            cmd += [f"--{k}", str(v)]
    cmd += ["--sids_file", ids_file, "--mapping_path", ids_file,
            "--src_img_dir", C["src_dir"], "--out_dir", out_dir, "--gpu", "0"]
    return cmd

def done(out_dir):
    return all(os.path.exists(f"{out_dir}/{i}.png") and os.path.exists(f"{out_dir}/{i}.json") for i in ids)

def worker(g, mine):
    for c in mine:
        od = f"{OUT}/{c['tag']}"
        os.makedirs(od, exist_ok=True)
        if done(od):
            log(f"gpu{g} {c['tag']} 완료됨 — 건너뜀"); continue
        cmd = build_cmd(c, od)
        open(f"{od}/cmd.txt", "w").write(f"CUDA_VISIBLE_DEVICES={g} PYTHONNOUSERSITE=1 " + " ".join(shlex.quote(x) for x in cmd) + "\n")
        for attempt in range(1, 4):
            t0 = time.time()
            log(f"gpu{g} {c['tag']} 시작 (시도 {attempt})")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONNOUSERSITE="1")
            with open(f"{od}/run.log", "a") as lf:
                rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
            ok = done(od)
            log(f"gpu{g} {c['tag']} 종료 rc={rc} {'완료' if ok else '미완'} ({time.time()-t0:.0f}s)")
            if ok: break
        else:
            log(f"gpu{g} {c['tag']} 3회 실패 — 다음 칸으로")

if "--dry" in sys.argv:                      # 실행하지 않고 명령만 보여준다 (체크리스트 A1 최종 확인용)
    for k, c in enumerate(cells):
        g = gpus[k % len(gpus)]
        print(f"[gpu{g}] {c['tag']}\n  CUDA_VISIBLE_DEVICES={g} " +
              " ".join(shlex.quote(x) for x in build_cmd(c, f"{OUT}/{c['tag']}")) + "\n")
    sys.exit(0)
log(f"=== {C['name']} [{mode}] 시작: 칸 {len(cells)}개 × 이미지 {len(ids)}장, GPU {gpus} ===")
assign = {g: cells[k::len(gpus)] for k, g in enumerate(gpus)}
th = [threading.Thread(target=worker, args=(g, assign[g])) for g in gpus]
for t in th: t.start()
for t in th: t.join()
allok = all(done(f"{OUT}/{c['tag']}") for c in cells)
log(f"=== 종료: {'전체 완료' if allok else '일부 미완'} ===")
if allok:
    open(f"{OUT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
