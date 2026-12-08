# -*- coding: utf-8 -*-
"""polite_wait_bw — 다른 런의 후속 체인이 Blackwell 을 기다리는 동안 내 Blackwell 작업(DiT 스왑 등)을 미룬다.

왜: irs256_p1·odeep256_p1 류 후속 체인(after_*.sh)은 Blackwell 연산 프로세스가 0개일 때만 DiT 스왑을 시작한다
    ("Blackwell 사용 중 — 5분 뒤 재확인"). 우리가 빈 메모리만 보고 계속 겹쳐 돌리면(11-17 사용자 지시) 그 체인은 끝없이 막힌다.
규칙: runs/*/logs/after_*.log 중 (내 런 접두어 제외) 마지막 줄이 7분 안의 "Blackwell 사용 중" 인 체인을 찾으면,
      그 체인이 그 뒤로 "DiT 끝" 을 남길 때까지(최대 90분) 기다린다. 기다리는 체인이 없으면 바로 끝난다(종료 코드 0).
사용: python polite_wait_bw.py <내 런 접두어(예: vmid256_)> [로그 파일]
"""
import glob, os, re, sys, time

E = "/data2/deepfake/exp256"
MINE = sys.argv[1]
LOGF = sys.argv[2] if len(sys.argv) > 2 else None
FRESH, CAP = 420, 5400


def log(m):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    if LOGF:
        open(LOGF, "a").write(line + "\n")


def last_line(p):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 4096))
            ls = [l for l in f.read().decode("utf-8", "ignore").splitlines() if l.strip()]
        return ls[-1] if ls else ""
    except Exception:
        return ""


def ts(line):
    m = re.match(r"\[(\d\d-\d\d \d\d:\d\d:\d\d)\]", line)
    return time.mktime(time.strptime(f"{time.strftime('%Y')}-{m.group(1)}", "%Y-%m-%d %H:%M:%S")) if m else None


def dit_done_since(p, t0):
    try:
        for l in open(p, encoding="utf-8", errors="ignore"):
            if "DiT 끝" in l:
                t = ts(l)
                if t is not None and t >= t0 - 60:
                    return True
    except Exception:
        pass
    return False


def waiting_chains():
    now, out = time.time(), []
    for lg in glob.glob(f"{E}/runs/*/logs/after_*.log"):
        run = lg.split("/runs/")[1].split("/")[0]
        if run.startswith(MINE):
            continue
        try:
            if now - os.path.getmtime(lg) > 600:
                continue
        except OSError:
            continue
        last = last_line(lg); t = ts(last)
        if "Blackwell 사용 중" in last and t is not None and now - t <= FRESH:
            out.append((run, lg))
    return out


done_runs = set()
while True:
    w = [x for x in waiting_chains() if x[0] not in done_runs]
    if not w:
        sys.exit(0)
    run, lg = w[0]; t0 = time.time()
    log(f"양보: {run} 의 후속 체인이 Blackwell 을 기다림 — 그 체인의 'DiT 끝' 까지 대기(최대 90분)")
    while not dit_done_since(lg, t0):
        if time.time() - t0 > CAP:
            log(f"양보 끝: {run} 90분 넘음 — 진행"); break
        time.sleep(60)
    else:
        log(f"양보 끝: {run} DiT 끝")
    done_runs.add(run)
