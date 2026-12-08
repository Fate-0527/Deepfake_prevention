# -*- coding: utf-8 -*-
"""polite_gpu — 공용 GPU 서버에서 "남이 쓰면 비키고, 비면 다시 붙는" 작업 러너.

쓰는 법은 README 참고. 핵심 함수 두 개만 알면 된다.
    gpu_busy(gpu)            남의 연산 프로세스가 그 GPU 를 쓰고 있으면 True
    run_politely(units, fn)  비었을 때만 한 조각씩 처리. 남이 오면 다음 조각을 안 집는다.

의존성 없음 (표준 라이브러리 + nvidia-smi).
"""
import os, re, subprocess, sys, time

# 내 작업임을 알리는 표식. 환경변수로 바꿔도 된다.
# 프로세스 명령줄에 이 문자열이 들어 있으면 "내 것"으로 본다 (ssh 로 띄운 원격 작업용).
MARK = os.environ.get("POLITE_MARK", "")


# ── 프로세스 식별 ──────────────────────────────────────────────────────────
def _ppid(pid):
    """부모 PID. stat 의 comm 에 괄호·공백이 들어갈 수 있어 마지막 ')' 뒤부터 자른다."""
    try:
        s = open(f"/proc/{pid}/stat").read()
        return int(s[s.rindex(")") + 2:].split()[1])
    except Exception:
        return None


def _is_descendant(pid, root):
    """pid 가 root 자신이거나 그 자손이면 True."""
    seen = 0
    while pid and pid > 1 and seen < 64:
        if pid == root:
            return True
        pid = _ppid(pid)
        seen += 1
    return False


def _cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except Exception:
        return ""


def _gpu_apps():
    """[(pid, gpu_index), ...] — GPU 를 점유 중인 연산 프로세스."""
    try:
        uu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=60)
        idx = {}
        for line in uu.stdout.strip().splitlines():
            i, u = [x.strip() for x in line.split(",")]
            idx[u] = int(i)
        ap = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=60)
        out = []
        for line in ap.stdout.strip().splitlines():
            p, u = [x.strip() for x in line.split(",")]
            out.append((int(p), idx.get(u, -1)))
        return out
    except Exception:
        return None            # 확인 실패 -> 호출부에서 "점유 중"으로 처리한다


def gpu_busy(gpu=None, extra_own=()):
    """남의 연산 프로세스가 GPU 를 쓰고 있으면 True.

    gpu       : 볼 GPU 번호. None 이면 전체. 리스트도 된다.
    extra_own : 추가로 "내 것"으로 칠 PID 들.
    확인에 실패하면 True 를 돌려준다 — 모르면 붙지 않는다.
    """
    apps = _gpu_apps()
    if apps is None:
        return True
    want = None if gpu is None else ({gpu} if isinstance(gpu, int) else set(gpu))
    me = os.getpid()
    for pid, gi in apps:
        if want is not None and gi not in want:
            continue
        if pid in extra_own:
            continue
        if _is_descendant(pid, me):            # 내가 띄운 자식/손자
            continue
        if MARK and MARK in _cmdline(pid):     # 표식이 박힌 내 작업 (원격 포함)
            continue
        return True
    return False


def who_is_on(gpu=None):
    """지금 GPU 를 쓰는 게 누구인지 사람이 읽게 찍어 준다 (디버깅용)."""
    apps = _gpu_apps()
    if apps is None:
        return "확인 실패"
    me = os.getpid()
    rows = []
    for pid, gi in apps:
        if gpu is not None and gi != gpu:
            continue
        mine = _is_descendant(pid, me) or (MARK and MARK in _cmdline(pid))
        rows.append(f"  gpu{gi} pid {pid} {'[내 것]' if mine else '[남의 것]'} {_cmdline(pid)[:70]}")
    return "\n".join(rows) or "  (비어 있음)"


# ── 대기 ──────────────────────────────────────────────────────────────────
def wait_until_free(gpu=None, period=600, tick=10, stop=None, log=print, extra_own=()):
    """GPU 가 빌 때까지 기다린다. 비면 True, stop() 이 True 가 되면 False.

    period 초마다 확인하되 tick 초씩 쪼개 자면서 stop() 을 본다.
    period 를 한 번에 자면, 할 일이 없어졌는데도 10분을 멍하니 자게 된다.
    """
    first = True
    while True:
        if stop and stop():
            return False
        if not gpu_busy(gpu, extra_own):
            if not first:
                log("[polite] GPU 비었음 — 재개")
            return True
        if first:
            log(f"[polite] 남의 작업 있음 — {period}초마다 재확인")
            first = False
        for _ in range(max(1, period // tick)):
            if stop and stop():
                return False
            time.sleep(tick)


# ── 러너 ──────────────────────────────────────────────────────────────────
def run_politely(units, fn, done=None, gpu=None, period=600, tick=10,
                 log=print, max_fail=3, extra_own=()):
    """units 를 한 조각씩 처리한다. 각 조각 직전에 GPU 점유를 다시 확인한다.

    units : 처리할 작업 목록 (문자열·튜플 등 아무거나)
    fn    : fn(unit) -> 성공하면 참. 한 조각이 한 번에 끝나야 한다.
    done  : done(unit) -> 이미 끝났으면 참. 재시작 시 건너뛰기용.
    반환  : (성공 수, 건너뛴 수, 실패 수)
    """
    ok = skip = fail = 0
    streak = 0
    todo = list(units)
    for n, u in enumerate(todo, 1):
        if done and done(u):
            skip += 1
            continue
        if not wait_until_free(gpu, period, tick, log=log, extra_own=extra_own):
            break
        log(f"[polite] ({n}/{len(todo)}) {u} 시작")
        t0 = time.time()
        try:
            r = fn(u)
        except Exception as e:
            log(f"[polite] {u} 예외: {type(e).__name__}: {e}")
            r = False
        if r is False:
            fail += 1
            streak += 1
            log(f"[polite] {u} 실패 (연속 {streak})")
            if streak >= max_fail:
                log(f"[polite] 연속 {max_fail}회 실패 — 중단")
                break
        else:
            ok += 1
            streak = 0
            log(f"[polite] {u} 완료 {time.time()-t0:.0f}s")
    log(f"[polite] 종료: 성공 {ok}, 건너뜀 {skip}, 실패 {fail}")
    return ok, skip, fail


# ── 출력 원자적 저장 ───────────────────────────────────────────────────────
def atomic_save(path, write):
    """write(tmp_path) 로 임시 파일에 쓰고 성공했을 때만 제자리로 옮긴다.

    도중에 죽어도 반쪽짜리 결과 파일이 남지 않는다. done() 판정이 믿을 수 있게 된다.
    """
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        write(tmp)
        os.replace(tmp, path)          # 같은 파일시스템 안에서는 원자적
        return True
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


if __name__ == "__main__":
    print("지금 GPU 상태:")
    print(who_is_on())
    print(f"\ngpu0 점유 중? {gpu_busy(0)}")
    print(f"gpu1 점유 중? {gpu_busy(1)}")
    print(f"전체 점유 중? {gpu_busy()}")
