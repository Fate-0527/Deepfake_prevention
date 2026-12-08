# -*- coding: utf-8 -*-
"""Blackwell 보조 워커. 로컬 run_cells.py 가 앞에서부터 처리하는 동안, 남은 이미지를
뒤에서부터 Blackwell 로 한 장씩 처리해 로컬 출력 폴더에 넣는다.

설계 원칙
- 로컬 run_cells 는 이 워커에 의존하지 않는다. 워커가 죽어도 로컬이 전부 끝낸다(순수 가속).
- 시드 정합: 공격 스크립트의 라운드 시드는 seed + 1000*idx + rnd 이고 idx 는 목록 내 위치다.
  한 장짜리 목록(idx=0)으로 돌리므로 --seed 를 7730 + 1000*k 로 넘겨 로컬과 같은 난수를 쓴다.
  (idx 는 시드 계산 외에 쓰이지 않음 — attack_cw_unbounded.py:408 확인)
- 배분: 로컬 GPU 큐(run_cells 와 같은 cells[k::n])마다 남은 장수를 세어, 더 많이 남은 큐의
  마지막 칸 마지막 이미지를 가져온다. 로컬이 지금 처리 중인 이미지는 건드리지 않는다.
- 반입: png 를 먼저, json 을 마지막에 원자적 rename 으로 넣는다(로컬의 완료 판정이 png+json).
  로컬이 먼저 만들었으면 덮어쓰지 않는다(충돌로 기록). 원격 산출물은 main_bw/ 에 따로 보관.
- 첫 작업은 동등성 파일럿: 로컬이 이미 만든 이미지 하나를 같은 시드로 다시 만들어 비교한다.

사용: bw_assist.py <config.json> [--dry]
"""
import os, sys, json, time, shlex, shutil, subprocess

CFG = sys.argv[1]
DRY = "--dry" in sys.argv
C = json.load(open(CFG))
E = "/data2/deepfake/exp256"
OUT = f"{C['out_root']}/main"
STASH = f"{C['out_root']}/main_bw"
LOG = f"{os.path.dirname(CFG)}/bw_assist.log"
PROV = f"{os.path.dirname(CFG)}/bw_provenance.tsv"
NAME = C["name"]
HOST, PORT = "deepfake@BLACKWELL_HOST", "2222"
RD = f"/home/deepfake/exp256_assist/{NAME}"            # 원격 작업 폴더
RPY = "/home/deepfake/miniforge3/envs/instantid/bin/python"
RW = "/home/deepfake/exp256_assist/weights"
SEED0 = C["common"]["seed"]
L2_TOL = 0.05                                          # 동등성: L2 상대 차이 5% 이내

ids = [l.strip() for l in open(C["ids_file"]) if l.strip()]
K = {s: k for k, s in enumerate(ids)}
cells = [dict(C["common"], **c) for c in C["cells"]]
gpus = C["gpus"][:max(1, min(len(C["gpus"]), len(cells)))]
queues = [cells[k::len(gpus)] for k in range(len(gpus))]   # run_cells 와 같은 배분

def log(m):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    if not DRY:
        open(LOG, "a").write(line + "\n")

def ssh(cmd, timeout=None):
    return subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=60",
                           "-p", PORT, HOST, cmd], capture_output=True, text=True, timeout=timeout)

def rsync(src, dst):
    return subprocess.run(["rsync", "-a", "-e", f"ssh -p {PORT}", src, dst],
                          capture_output=True, text=True).returncode

def done(tag, sid):
    return os.path.exists(f"{OUT}/{tag}/{sid}.png") and os.path.exists(f"{OUT}/{tag}/{sid}.json")

def local_current():
    """각 로컬 큐가 지금 처리 중일 이미지 = 첫 미완 칸의 첫 미완 이미지 (앞에서부터 처리)"""
    cur = set()
    for q in queues:
        for c in q:
            und = [s for s in ids if not done(c["tag"], s)]
            if und:
                cur.add((c["tag"], und[0])); break
    return cur

def pick(busy):
    cur = local_current()
    best = None
    for q in queues:
        rem = [(c["tag"], s) for c in q for s in ids
               if not done(c["tag"], s) and (c["tag"], s) not in cur and (c["tag"], s) not in busy]
        if rem and (best is None or len(rem) > len(best)):
            best = rem
    return best[-1] if best else None                  # 가장 많이 남은 큐의 꼬리

def remote_cmd(c, sid):
    args = [RPY, f"{RD}/attack_cw_unbounded.py"]
    for k, v in c.items():
        if k in ("tag", "intent", "seed"): continue
        if isinstance(v, bool):
            if v: args.append(f"--{k}")
        else:
            args += [f"--{k}", str(v)]
    one = f"{RD}/ids/{sid}.txt"
    args += ["--seed", str(SEED0 + 1000 * K[sid]),
             "--sids_file", one, "--mapping_path", one,
             "--src_img_dir", f"{RD}/src", "--out_dir", f"{RD}/out/{c['tag']}", "--gpu", "0",
             "--irse_ckpt", f"{RW}/irse101.tar", "--r50_onnx", f"{RW}/arcface_w600k_r50.onnx",
             "--antelope_root", "/home/deepfake/Proactive_Defense/InstantID-faceswap"]
    return (f"mkdir -p {RD}/ids {RD}/out/{c['tag']} && echo {sid} > {one} && "
            f"CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 "
            + " ".join(shlex.quote(a) for a in args)
            + f" >> {RD}/out/{c['tag']}/{sid}.log 2>&1")

def run_remote(c, sid, into):
    """원격에서 한 장 처리 후 into/<tag>/ 로 회수. 성공하면 json dict 를 돌려준다."""
    tag = c["tag"]
    ssh(f"rm -f {RD}/out/{tag}/{sid}.png {RD}/out/{tag}/{sid}.json")
    t0 = time.time()
    r = ssh(remote_cmd(c, sid))
    os.makedirs(f"{into}/{tag}", exist_ok=True)
    rsync(f"{HOST}:{RD}/out/{tag}/{sid}.png", f"{into}/{tag}/")
    rsync(f"{HOST}:{RD}/out/{tag}/{sid}.json", f"{into}/{tag}/")
    rsync(f"{HOST}:{RD}/out/{tag}/{sid}.log", f"{into}/{tag}/")
    ok = os.path.exists(f"{into}/{tag}/{sid}.png") and os.path.exists(f"{into}/{tag}/{sid}.json")
    return (json.load(open(f"{into}/{tag}/{sid}.json")) if ok else None), r.returncode, time.time() - t0

def setup():
    local_md5 = subprocess.run(["md5sum", C["script"]], capture_output=True, text=True).stdout.split()[0]
    ssh(f"mkdir -p {RD}/src {RD}/ids {RD}/out {RW} && "
        f"[ -f {RW}/irse101.tar ] || cp /tmp/irse101.tar {RW}/ ; "
        f"[ -f {RW}/arcface_w600k_r50.onnx ] || cp /tmp/arcface_w600k_r50.onnx {RW}/")
    rsync(C["script"], f"{HOST}:{RD}/attack_cw_unbounded.py")
    lst = f"/tmp/bw_assist_{NAME}_src.txt"
    open(lst, "w").write("\n".join(f"{s}.png" for s in ids) + "\n")
    subprocess.run(["rsync", "-a", "-e", f"ssh -p {PORT}", f"--files-from={lst}",
                    C["src_dir"] + "/", f"{HOST}:{RD}/src/"], check=True)
    rm = ssh(f"md5sum {RD}/attack_cw_unbounded.py {RW}/irse101.tar {RW}/arcface_w600k_r50.onnx; "
             f"ls {RD}/src | wc -l").stdout.split()
    want = {"attack": local_md5, "irse": "b336459adfcf9541a7f762ea46962479",
            "r50": "3f35d5cf27e6adff446edaab8b473d0e"}
    got = {"attack": rm[0], "irse": rm[2], "r50": rm[4]}
    nsrc = int(rm[-1])
    bad = [k for k in want if want[k] != got[k]]
    log(f"원격 준비: 스크립트·가중치 md5 {'일치' if not bad else '불일치 ' + str(bad)}, 소스 {nsrc}장")
    return not bad and nsrc == len(ids)

def pilot():
    """로컬이 이미 만든 이미지 하나를 같은 시드로 원격에서 다시 만들어 비교한다."""
    for c in cells:
        for s in ids:
            if done(c["tag"], s):
                ref = json.load(open(f"{OUT}/{c['tag']}/{s}.json"))
                log(f"[파일럿] {c['tag']}/{s} (k={K[s]}, seed {SEED0 + 1000*K[s]}) 원격 재생성")
                got, rc, dt = run_remote(c, s, f"{STASH}_pilot")
                if got is None:
                    log(f"[파일럿] 실패 rc={rc}"); return False, None
                rows = []
                for key in ("L2", "Linf", "s_vae", "s_id", "psnr", "viol"):
                    if key in ref and key in got:
                        rows.append(f"{key} 로컬 {ref[key]:.4f} / 원격 {got[key]:.4f}")
                rel = abs(got["L2"] - ref["L2"]) / max(ref["L2"], 1e-9)
                viol0 = got.get("viol", 0) <= 1e-6
                ok = rel <= L2_TOL and viol0
                log("[파일럿] " + " | ".join(rows))
                log(f"[파일럿] L2 상대차 {rel*100:.2f}% (허용 {L2_TOL*100:.0f}%), viol=0 {viol0}, "
                    f"소요 {dt:.0f}s -> {'통과' if ok else '불통과'}")
                return ok, dt
    log("[파일럿] 비교할 로컬 완료 이미지가 없음"); return False, None

def main():
    if DRY:
        for q_i, q in enumerate(queues):
            print(f"로컬 gpu{gpus[q_i]} 큐: {[c['tag'] for c in q]}")
        print("로컬 처리 중 추정:", sorted(local_current()))
        busy, order = set(), []
        for _ in range(8):
            p = pick(busy)
            if not p: break
            busy.add(p); order.append(f"{p[0]}/{p[1]}(k={K[p[1]]})")
        print("Blackwell 첫 8장 순서:", order)
        c0 = next(c for c in cells if c["tag"] == order[0].split("/")[0]) if order else None
        if c0: print("\n원격 명령 예:\n ", remote_cmd(c0, order[0].split("/")[1].split("(")[0]))
        return
    if not setup():
        log("원격 준비 실패 — 중단"); sys.exit(1)
    ok, dt = pilot()
    if not ok:
        log("동등성 파일럿 불통과 — 보조 중단 (로컬은 영향 없음)"); sys.exit(2)
    if not os.path.exists(PROV):
        open(PROV, "w").write("time\ttag\tsid\tk\tresult\tsec\n")
    busy, fails = set(), 0
    while not os.path.exists(f"{OUT}/DONE"):
        p = pick(busy)
        if p is None:
            log("남은 이미지 없음(로컬 처리 중인 것 제외) — 보조 종료"); break
        tag, sid = p
        c = next(x for x in cells if x["tag"] == tag)
        busy.add(p)
        log(f"{tag}/{sid} (k={K[sid]}) 시작")
        got, rc, dt = run_remote(c, sid, STASH)
        if got is None:
            fails += 1
            log(f"{tag}/{sid} 실패 rc={rc} ({dt:.0f}s) — 로컬에 맡긴다 (연속 실패 {fails})")
            open(PROV, "a").write(f"{time.strftime('%m-%d %H:%M')}\t{tag}\t{sid}\t{K[sid]}\tfail\t{dt:.0f}\n")
            if fails >= 3:
                log("연속 3회 실패 — 보조 중단"); sys.exit(3)
            continue
        fails = 0
        if done(tag, sid):
            res = "collision_kept_local"
        else:
            os.makedirs(f"{OUT}/{tag}", exist_ok=True)
            for ext in ("png", "json"):                    # json 을 마지막에: 로컬 완료 판정 보호
                tmp = f"{OUT}/{tag}/.{sid}.{ext}.bw"
                shutil.copy2(f"{STASH}/{tag}/{sid}.{ext}", tmp)
                os.rename(tmp, f"{OUT}/{tag}/{sid}.{ext}")
            res = "bw"
        log(f"{tag}/{sid} 완료 L2 {got['L2']:.3f} s_vae {got['s_vae']:.3f} s_id {got['s_id']:.3f} "
            f"({dt:.0f}s) -> {res}")
        open(PROV, "a").write(f"{time.strftime('%m-%d %H:%M')}\t{tag}\t{sid}\t{K[sid]}\t{res}\t{dt:.0f}\n")
    log("=== 보조 종료 ===")

main()
