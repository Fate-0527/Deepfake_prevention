# -*- coding: utf-8 -*-
"""config 의 칸들을 원격 Blackwell 에서 스왑한다.
   사용: run_cidr_cells.py <config.json> <pilot|main> [모델]

짝짓기는 정본 csv (csv/clean_<ds>.csv) 에서만 가져온다 — 소스·타깃을 각각
정렬해 zip 하면 엉뚱한 타깃과 짝이 된다(기록된 버그). 칸마다 바뀌는 것은
SRC_OVERRIDE_DIR 하나이고 타깃과 짝은 전 조건이 공유한다.

clean 조건(보호 없음)을 항상 같이 돌린다 — CIDR 의 분모가 거기서 나온다.
재개: 칸의 모든 png 가 있으면 건너뛴다.  끝나면 <swap_root>/<model>/DONE.
"""
import os, sys, csv, json, time, subprocess

E = "/data2/deepfake/exp256"
BW_HOST, BW_PORT = "deepfake@BLACKWELL_HOST", "2222"
BW_PY = "~/Proactive_Defense/envs/protect_image/bin/python"
MODELS = {
 "klein9b":  ("KLEIN_SIZE=9b", "/tmp/klein_swap_pair.py"),
 "klein4b":  ("KLEIN_SIZE=4b", "/tmp/klein_swap_pair.py"),
 "qwen2511": ("QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 "
              "BFS_LORA=bfs_head_v5_2511_original.safetensors",
              "/tmp/qwen_batch_lora_pair.py"),
 "qwen2509": ("QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 "
              "BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors",     # run_main.sh 와 같은 LoRA
              "/tmp/qwen_batch_lora_pair.py"),
}

cfg_path, mode = sys.argv[1], sys.argv[2]
MODEL = sys.argv[3] if len(sys.argv) > 3 else "klein9b"
assert mode in ("pilot", "main") and MODEL in MODELS
C = json.load(open(cfg_path))
NAME = C["name"]
OUT_LOCAL = f"{C['out_root']}/{mode}"
SWAP_ROOT = f"{os.path.dirname(C['out_root'])}/swaps/{MODEL}"
RW = f"/tmp/exp256/cells/{NAME}_{mode}"            # 원격 작업 폴더
os.makedirs(SWAP_ROOT, exist_ok=True)
os.makedirs(f"{E}/logs", exist_ok=True)
LOG = f"{SWAP_ROOT}/swap.log"

ids = [l.strip() for l in open(C["pilot"]["ids_file"] if mode == "pilot" else C["ids_file"]) if l.strip()]
tags = [c["tag"] for c in C["cells"]]
if mode == "pilot":
    tags = [t for t in tags if t in set(C["pilot"]["cells"])]

def log(m):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f: f.write(line + "\n")

def ssh(cmd, lock=False):
    base = ["ssh", "-p", BW_PORT, BW_HOST, cmd]
    if lock:                       # Blackwell GPU0 은 한 번에 한 스왑만
        base = ["flock", "/tmp/exp256_bw_gpu0.lock"] + base
    return subprocess.run(base, capture_output=True, text=True)

def push(local, remote):
    return subprocess.run(["rsync", "-a", "-e", f"ssh -p {BW_PORT}",
                           local.rstrip("/") + "/", f"{BW_HOST}:{remote}/"]).returncode
def pull(remote, local):
    os.makedirs(local, exist_ok=True)
    return subprocess.run(["rsync", "-a", "-e", f"ssh -p {BW_PORT}",
                           f"{BW_HOST}:{remote}/", local.rstrip("/") + "/"]).returncode

# ── 1) 정본 짝에서 이 이미지들만 뽑아 원격 경로로 다시 쓴다 ───────────────
PAIRS = C.get("pairs_canon", f"{E}/csv/clean_celeba.csv")   # 정본 짝 (config 로 바꿀 수 있음, 기본은 기존 200쌍)
rows = {r["pair_id"]: r for r in csv.DictReader(open(PAIRS))}
missing = [i for i in ids if i not in rows]
if missing:
    sys.exit(f"[cidr] 정본 짝에 없는 이미지: {missing}")
log(f"=== {NAME}[{mode}] / {MODEL} : {len(tags)}칸 + clean, 이미지 {len(ids)}장 ===")

os.makedirs(f"{E}/csv/cells", exist_ok=True)
loc_csv = f"{E}/csv/cells/{NAME}_{mode}.csv"
with open(loc_csv, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pair_id", "source", "target"])
    for i in ids:
        w.writerow([i, f"{RW}/clean_src/{i}.png",
                       f"{RW}/tgt/{os.path.basename(rows[i]['target'])}"])
log(f"짝 {len(ids)}쌍 — 정본 {os.path.basename(PAIRS)} 역순 짝짓기 그대로")

# ── 2) 원본 소스·타깃을 원격으로 (필요한 것만) ─────────────────────────────
ssh(f"mkdir -p {RW}/clean_src {RW}/tgt")
stage = f"{E}/.cidr_stage/{NAME}_{mode}"   # /data2 안에 둬야 하드링크가 된다
for sub, srcdir, names in (("clean_src", f"{E}/src256/celeba", [f"{i}.png" for i in ids]),
                           ("tgt", f"{E}/tgt256/celeba",
                            [os.path.basename(rows[i]["target"]) for i in ids])):
    os.makedirs(f"{stage}/{sub}", exist_ok=True)
    for n in names:
        if not os.path.exists(f"{stage}/{sub}/{n}"):
            os.link(f"{srcdir}/{n}", f"{stage}/{sub}/{n}")
    push(f"{stage}/{sub}", f"{RW}/{sub}")
subprocess.run(["scp", "-P", BW_PORT, loc_csv, f"{BW_HOST}:{RW}/pairs.csv"],
               capture_output=True)

# ── 3) 조건별로 스왑 ────────────────────────────────────────────────────────
ENVV, SCRIPT = MODELS[MODEL]
def run_cond(tag, src_local):
    dst = f"{SWAP_ROOT}/{tag}"
    have = len([f for f in os.listdir(dst)] if os.path.isdir(dst) else [])
    if have >= len(ids):
        log(f"{tag} 완료됨 — 건너뜀"); return True
    ov = ""
    if src_local is not None:                      # 보호본 조건
        ssh(f"rm -rf {RW}/s_{tag}; mkdir -p {RW}/s_{tag}")
        if push(src_local, f"{RW}/s_{tag}") != 0:
            log(f"{tag} 전송 실패"); return False
        ov = f"SRC_OVERRIDE_DIR={RW}/s_{tag} "
    t0 = time.time()
    log(f"{tag} 스왑 시작")
    r = ssh(f"rm -rf {RW}/out_{tag}; CUDA_VISIBLE_DEVICES=0 {ov}{ENVV} "
            f"PAIRS_CSV={RW}/pairs.csv OUT={RW}/out_{tag} {BW_PY} {SCRIPT}", lock=True)
    with open(LOG, "a") as f:
        f.write(r.stdout[-2000:] + "\n" + r.stderr[-2000:] + "\n")
    pull(f"{RW}/out_{tag}", dst)
    n = len([f for f in os.listdir(dst) if f.endswith(".png")]) if os.path.isdir(dst) else 0
    log(f"{tag} 종료 rc={r.returncode} {n}/{len(ids)}장 ({int(time.time()-t0)}s)")
    return n >= len(ids)

ok = run_cond("clean", None)
for t in tags:
    cell = f"{OUT_LOCAL}/{t}"
    if not os.path.isdir(cell):
        log(f"{t} 보호본 없음 — 건너뜀"); ok = False; continue
    ok = run_cond(t, cell) and ok

if ok:
    open(f"{SWAP_ROOT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    log("=== 전체 완료 ===")
else:
    log("=== 일부 조건 미완료 — DONE 표식 없음 ===")
sys.exit(0 if ok else 1)
