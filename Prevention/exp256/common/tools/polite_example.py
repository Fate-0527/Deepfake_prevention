# -*- coding: utf-8 -*-
"""polite_gpu 사용 예시 — 기존 스크립트를 한 장씩 호출하는 가장 흔한 형태.

    python polite_example.py --gpu 0 --in ./data/source --out ./results

이 파일을 자기 작업에 맞게 고치면 된다. 고칠 곳은 units / done / work 세 군데뿐이다.
"""
import argparse, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import polite_gpu as pg

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--period", type=int, default=600, help="점유 중일 때 재확인 간격(초)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

LOG = os.path.join(a.out, "polite.log")
def log(*s):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] " + " ".join(str(x) for x in s)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

# ── 1. 작업을 '한 조각' 단위로 쪼갠다 ──────────────────────────────────────
#    조각이 작을수록 남이 들어왔을 때 빨리 비켜 줄 수 있다.
#    반대로 너무 작으면 모델 로딩 비용이 조각마다 붙는다. 보통 1~30분이 적당하다.
units = sorted(f for f in os.listdir(a.inp) if f.endswith((".png", ".jpg", ".jpeg")))

# ── 2. 이미 끝난 조각 판정 ────────────────────────────────────────────────
def done(u):
    return os.path.exists(os.path.join(a.out, u))

# ── 3. 한 조각 처리 ───────────────────────────────────────────────────────
def work(u):
    dst = os.path.join(a.out, u)
    tmp = dst + ".tmp"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
    r = subprocess.run(
        [sys.executable, "my_infer.py", "--src", os.path.join(a.inp, u), "--dst", tmp],
        env=env, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        log("  실패:", (r.stderr or "").strip().splitlines()[-1:] or "출력 없음")
        if os.path.exists(tmp):
            os.remove(tmp)
        return False
    os.replace(tmp, dst)          # 성공했을 때만 제자리로 — 반쪽 파일을 안 남긴다
    return True

log("=== 시작 ===")
log("현재 GPU 상태:\n" + pg.who_is_on(a.gpu))
pg.run_politely(units, work, done=done, gpu=a.gpu, period=a.period, log=log)
