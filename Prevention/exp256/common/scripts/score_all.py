# -*- coding: utf-8 -*-
"""exp256 통합 채점.  사용: score_all.py [celeba|vgg] [--no-lpips] [--no-fid]

산출 (results/ 아래 CSV + 화면 표):
  A. 보호본 화질   원본 소스 ↔ 보호본          Linf, 평균|d|, MSE, PSNR, SSIM, LPIPS, FID
  B. 합성 교란량   원본 합성 ↔ 보호본 합성      MSE, L2, PSNR, SSIM      (모델별 + 평균)
  C. 방어 성능     소스 원본 ↔ 보호본 합성      ISM, CIDR                 (모델별 + 평균)
  D. 신원 유지율   clean 합성의 ISM 과 임계값 미만 비율 (조건 유효성 검증)
  E. 생성 시간     로그에서 조건별 소요 시간 파싱
  F. 보조 지표     clean 합성 ↔ 보호본 합성 의 ArcFace 유사도 (NullSwap 관례)

기준 이미지는 전부 src256 (PNG). 모든 조건이 같은 원본을 본다.
"""
import os, re, sys, csv, glob, math, time, io
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import cv2
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

E = "/data2/deepfake/exp256"
P = "/data2/deepfake/DeepFake_Prevention/Prevention"
IR = f"{P}/Instant/InstantID-faceswap"
if not os.path.isdir(IR):
    IR = f"{P}/InstantID-faceswap"
DS = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "celeba"
USE_LPIPS = "--no-lpips" not in sys.argv
USE_FID = "--no-fid" not in sys.argv

MODELS = ["qwen2509", "qwen2511", "klein4b", "klein9b"]
# 구 설정(ours8/ours12)은 _archive 로 옮겼다. 그 수치는 results CSV 에 보존돼 있다.
CONDS = ["o800e8", "o800e12", "o200e8", "fs8", "fs12", "init", "anti", "dfrap"]
NAME = {"o800e8": "Ours 800 e8", "o800e12": "Ours 800 e12", "o200e8": "Ours 200 e8", "fs8": "FaceShield eps8",
        "fs12": "FaceShield eps12", "init": "Initiative", "anti": "Anti-Forgery", "dfrap": "DF-RAP"}
TH = 0.28          # antelopev2(glintr100) 동일인 판정 임계값
ids = [l.strip() for l in open(f"{E}/ids_{DS}.txt") if l.strip()]
os.makedirs(f"{E}/results", exist_ok=True)

src_path = lambda i: f"{E}/src256/{DS}/{i}.png"
prot_path = lambda c, i: f"{E}/prot/{DS}/{c}/{i}.png"
swap_path = lambda c, m, i: f"{E}/swaps/{DS}/{c}/{m}/{i}.png"


# ---------------------------------------------------------------- 공통 도구
def load01(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.


_lp = None
def lpips_fn(a, b):
    global _lp
    import torch
    if _lp is None:
        import lpips
        torch.set_num_threads(10)
        _lp = lpips.LPIPS(net="alex", verbose=False).eval()
    with torch.no_grad():
        t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1
        return float(_lp(t(a), t(b)).item())


_inc = None
def inception_feat(a):
    global _inc
    import torch
    if _inc is None:
        from pytorch_fid.inception import InceptionV3
        _inc = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval()
    with torch.no_grad():
        f = _inc(torch.from_numpy(a).permute(2, 0, 1)[None])[0]
        return f.squeeze(-1).squeeze(-1)[0].numpy()      # (2048,)


def frechet(m1, s1, m2, s2, eps=1e-6):
    from scipy import linalg
    d = m1 - m2
    cm, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(cm).all():
        off = np.eye(s1.shape[0]) * eps
        cm = linalg.sqrtm((s1 + off).dot(s2 + off))
    return float(d.dot(d) + np.trace(s1) + np.trace(s2) - 2 * np.trace(np.real(cm)))


_app = None
_emb_cache = {}
def arcface(p):
    """얼굴 임베딩. 실패 시 None."""
    global _app
    if p in _emb_cache:
        return _emb_cache[p]
    if _app is None:
        from insightface.app import FaceAnalysis
        _app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                            allowed_modules=["detection", "recognition"])
        _app.prepare(ctx_id=-1, det_size=(320, 320))
        _app.det_model.det_thresh = 0.05
    e = None
    if os.path.exists(p):
        im = cv2.imread(p)
        f = _app.get(im) if im is not None else None
        if f:
            b = max(f, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            v = b.embedding
            e = v / np.linalg.norm(v)
    _emb_cache[p] = e
    return e


def write_csv(name, header, rows):
    with open(f"{E}/results/{name}_{DS}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  -> results/{name}_{DS}.csv", flush=True)


# ---------------------------------------------------------------- A. 보호본 화질
def table_A():
    print(f"\n=== A. 보호본 화질 (원본 소스 ↔ 보호본, {DS}) ===", flush=True)
    hdr = f"{'조건':16s} {'n':>4s} {'Linf':>6s} {'평균|d|':>7s} {'MSE':>9s} {'PSNR':>7s} {'SSIM':>7s}"
    if USE_LPIPS: hdr += f" {'LPIPS':>7s}"
    if USE_FID:   hdr += f" {'FID':>7s}"
    print(hdr, flush=True)
    rows = []
    src_feat = None
    if USE_FID:
        sf = [inception_feat(load01(src_path(i))) for i in ids if os.path.exists(src_path(i))]
        sf = np.stack(sf, 0)
        src_feat = (sf.mean(0), np.cov(sf, rowvar=False))
    for c in CONDS:
        L, M, MSE, S, LP, F = [], [], [], [], [], []
        for i in ids:
            p = prot_path(c, i)
            if not os.path.exists(p):
                continue
            a, b = load01(src_path(i)), load01(p)
            d = np.abs(a - b) * 255
            L.append(d.max()); M.append(d.mean())
            MSE.append(float(((a - b) ** 2).mean()))
            S.append(float(ssim_fn(a, b, channel_axis=2, data_range=1.0)))
            if USE_LPIPS: LP.append(lpips_fn(a, b))
            if USE_FID:   F.append(inception_feat(b))
        if not MSE:
            print(f"{NAME[c]:16s} 자산 없음", flush=True); continue
        mse = float(np.mean(MSE)); psnr = 10 * math.log10(1 / max(mse, 1e-12))
        row = [c, len(MSE), f"{np.mean(L):.1f}", f"{np.mean(M):.2f}", f"{mse:.6f}",
               f"{psnr:.2f}", f"{np.mean(S):.4f}"]
        line = (f"{NAME[c]:16s} {len(MSE):4d} {np.mean(L):6.1f} {np.mean(M):7.2f} "
                f"{mse:9.6f} {psnr:7.2f} {np.mean(S):7.4f}")
        if USE_LPIPS:
            row.append(f"{np.mean(LP):.4f}"); line += f" {np.mean(LP):7.4f}"
        if USE_FID:
            ff = np.stack(F, 0)
            fid = frechet(src_feat[0], src_feat[1], ff.mean(0), np.cov(ff, rowvar=False))
            row.append(f"{fid:.2f}"); line += f" {fid:7.2f}"
        rows.append(row); print(line, flush=True)
    if USE_FID:
        print("  주의: 표본 200장의 FID 는 2048차원 공분산이 저랭크라 절대값 해석에 한계가 있다.", flush=True)
        print("        조건 간 상대 비교로만 읽는다.", flush=True)
    h = ["cond", "n", "Linf", "mean_abs_delta", "MSE", "PSNR", "SSIM"]
    if USE_LPIPS: h.append("LPIPS")
    if USE_FID:   h.append("FID")
    write_csv("A_protected_quality", h, rows)


# ---------------------------------------------------------------- B. 합성 교란량
def table_B():
    print(f"\n=== B. 합성 교란량 (원본 합성 ↔ 보호본 합성, {DS}) ===", flush=True)
    print(f"{'조건':16s} {'모델':10s} {'n':>4s} {'MSE':>9s} {'L2':>7s} {'PSNR':>7s} {'SSIM':>7s}", flush=True)
    rows = []
    for c in CONDS:
        per = []
        for m in MODELS:
            MSE, L2, P_, S = [], [], [], []
            for i in ids:
                pc, pp = swap_path("clean", m, i), swap_path(c, m, i)
                if not (os.path.exists(pc) and os.path.exists(pp)):
                    continue
                a, b = load01(pc), load01(pp)
                if a.shape != b.shape:
                    b = np.asarray(Image.open(pp).convert("RGB").resize((a.shape[1], a.shape[0])), np.float32) / 255.
                mse = float(((a - b) ** 2).mean())
                MSE.append(mse); L2.append(math.sqrt(mse))
                P_.append(10 * math.log10(1 / max(mse, 1e-12)))
                S.append(float(ssim_fn(a, b, channel_axis=2, data_range=1.0)))
            if not MSE:
                continue
            v = (np.mean(MSE), np.mean(L2), np.mean(P_), np.mean(S))
            per.append(v)
            rows.append([c, m, len(MSE), f"{v[0]:.6f}", f"{v[1]:.4f}", f"{v[2]:.2f}", f"{v[3]:.4f}"])
            print(f"{NAME[c]:16s} {m:10s} {len(MSE):4d} {v[0]:9.6f} {v[1]:7.4f} {v[2]:7.2f} {v[3]:7.4f}", flush=True)
        if per:
            a = np.array(per)
            rows.append([c, "AVG", "", f"{a[:,0].mean():.6f}", f"{a[:,1].mean():.4f}",
                         f"{a[:,2].mean():.2f}", f"{a[:,3].mean():.4f}"])
            print(f"{NAME[c]:16s} {'평균':10s} {'':>4s} {a[:,0].mean():9.6f} {a[:,1].mean():7.4f} "
                  f"{a[:,2].mean():7.2f} {a[:,3].mean():7.4f}", flush=True)
    write_csv("B_swap_disruption", ["cond", "model", "n", "MSE", "L2", "PSNR", "SSIM"], rows)


# ---------------------------------------------------------------- C·D. 방어 성능
def table_CD():
    print(f"\n=== D. clean 합성 유효성 ({DS}) ===", flush=True)
    src = {i: arcface(src_path(i)) for i in ids}
    clean_ism, rows_d = {}, []
    for m in MODELS:
        v = [float(arcface(swap_path("clean", m, i)) @ src[i]) for i in ids
             if src.get(i) is not None and arcface(swap_path("clean", m, i)) is not None]
        if not v:
            print(f"{m:10s} 자산 없음", flush=True); continue
        v = np.array(v); clean_ism[m] = float(v.mean())
        below = float((v < TH).mean())
        rows_d.append([m, len(v), f"{v.mean():.4f}", f"{np.median(v):.4f}", f"{below*100:.1f}"])
        note = "  <- 임계값 미만 과다, 해석 주의" if below > 0.3 else ""
        print(f"{m:10s} n={len(v):3d} clean ISM {v.mean():.4f} (중앙 {np.median(v):.4f}) "
              f"| {TH} 미만 {below*100:5.1f}%{note}", flush=True)
    write_csv("D_clean_validity", ["model", "n", "ISM_mean", "ISM_median", "below_th_pct"], rows_d)

    print(f"\n=== C. 방어 성능 (소스 원본 ↔ 보호본 합성, {DS}) ===", flush=True)
    print(f"{'조건':16s} {'모델':10s} {'n':>4s} {'ISM':>7s} {'CIDR':>7s}", flush=True)
    rows = []
    for c in CONDS:
        per = []
        for m in MODELS:
            if m not in clean_ism:
                continue
            v = [float(arcface(swap_path(c, m, i)) @ src[i]) for i in ids
                 if src.get(i) is not None and arcface(swap_path(c, m, i)) is not None]
            if not v:
                continue
            ip = float(np.mean(v))
            cidr = max(0.0, 1 - (1 - clean_ism[m]) / (1 - ip))
            per.append((ip, cidr))
            rows.append([c, m, len(v), f"{ip:.4f}", f"{cidr:.4f}"])
            print(f"{NAME[c]:16s} {m:10s} {len(v):4d} {ip:7.4f} {cidr:7.4f}", flush=True)
        if per:
            a = np.array(per)
            rows.append([c, "AVG", "", f"{a[:,0].mean():.4f}", f"{a[:,1].mean():.4f}"])
            print(f"{NAME[c]:16s} {'평균':10s} {'':>4s} {a[:,0].mean():7.4f} {a[:,1].mean():7.4f}", flush=True)
    write_csv("C_defense", ["cond", "model", "n", "ISM", "CIDR"], rows)

    print(f"\n=== F. 보조: 원본 합성 ↔ 보호본 합성 신원 유사도 (NullSwap 관례) ===", flush=True)
    rows_f = []
    for c in CONDS:
        per = []
        for m in MODELS:
            v = [float(arcface(swap_path(c, m, i)) @ arcface(swap_path("clean", m, i))) for i in ids
                 if arcface(swap_path(c, m, i)) is not None and arcface(swap_path("clean", m, i)) is not None]
            if not v:
                continue
            per.append(np.mean(v))
            rows_f.append([c, m, len(v), f"{np.mean(v):.4f}"])
        if per:
            rows_f.append([c, "AVG", "", f"{np.mean(per):.4f}"])
            print(f"{NAME[c]:16s} 평균 {np.mean(per):.4f}", flush=True)
    write_csv("F_swapsim", ["cond", "model", "n", "ArcFace_sim"], rows_f)


# ---------------------------------------------------------------- E/G. 소요 시간
# 실험이 여러 차례에 나뉘어 돌았기 때문에(OOM 재시작, 포트 오류 후 재실행, 재생성),
# 한 조건의 기록이 여러 줄로 흩어져 있다. 장당 시간은 sum(sec)/sum(n) 으로 집계한다.
# 이 집계는 같은 이미지를 두 번 만든 경우에도 분자·분모가 함께 늘어 비율이 보존된다.
TIME_LOGS = [
    f"{E}/logs/main_{DS}.log",
    f"{P}/exp256_prot_ours.log",
    f"{P}/exp256_prot_fs.log",
    f"{P}/exp256_fs_redo_driver.log",
    f"{P}/exp256_swap_driver.log",
]
# [prot] ours8 = 200/200 (3539s)   또는   [prot] ours8/celeba = 200/200 (3539s)
RE_PROT = re.compile(r"\[prot\] (\w+?)(?:/(\w+))? = (\d+)/\d+ \((\d+)s\)")
# [fs] celeba_8_redo = 200/200 (이번에 118장, 631s)
RE_FSR = re.compile(r"\[fs\] (\w+?)_(\d+)\w* = \d+/\d+ \(이번에 (\d+)장, (\d+)s\)")
# [swap] celeba/clean/klein4b = 200/200 (343s)
RE_SWAP = re.compile(r"\[swap\] (\w+)/(\w+)/(\w+) = (\d+)/\d+ \((\d+)s\)")
# prot_baselines.py 자체 로그: [init] 완료 200장 | ... | 6s (0.1분, 장당 0.03s)
RE_SELF = re.compile(r"\[(init|anti)\] 완료 (\d+)장 .*?\| (?:(\d+)s|([\d.]+)분)")

# 어느 자원에서 돌았는지. 장당 시간을 가로로 비교할 때 반드시 함께 읽어야 한다.
DEVICE = {"ours8": "Blackwell RTX6000", "ours12": "Blackwell RTX6000"}
LOCAL = "로컬 A6000"


def _collect():
    """(prot, swap) 누적 기록. 값은 [총 장수, 총 초, 기록 수]."""
    prot, swap = {}, {}
    for path in TIME_LOGS:
        if not os.path.exists(path):
            continue
        for line in io.open(path, encoding="utf-8", errors="ignore"):
            mo = RE_PROT.search(line)
            if mo:
                cond, ds, n, sec = mo.group(1), mo.group(2), int(mo.group(3)), int(mo.group(4))
                if n and (ds is None or ds == DS):
                    a = prot.setdefault(cond, [0, 0, 0])
                    a[0] += n; a[1] += sec; a[2] += 1
                continue
            mo = RE_FSR.search(line)
            if mo:
                ds, eps, n, sec = mo.group(1), mo.group(2), int(mo.group(3)), int(mo.group(4))
                if n and ds == DS:
                    a = prot.setdefault(f"fs{eps}", [0, 0, 0])
                    a[0] += n; a[1] += sec; a[2] += 1
                continue
            mo = RE_SWAP.search(line)
            if mo:
                ds, cond, m, n, sec = (mo.group(1), mo.group(2), mo.group(3),
                                       int(mo.group(4)), int(mo.group(5)))
                if n and ds == DS:
                    a = swap.setdefault(m, [0, 0, 0])
                    a[0] += n; a[1] += sec; a[2] += 1
    # init/anti 는 run_main.sh 가 아닌 별도 실행으로 채워진 적이 있어
    # 드라이버 로그에 기록이 없을 수 있다. 각 방법의 자체 로그를 보조로 읽는다.
    for meth in ("init", "anti"):
        if meth in prot:
            continue
        path = f"{E}/logs/{meth}_{DS}.log"
        if not os.path.exists(path):
            continue
        txt = io.open(path, encoding="utf-8", errors="ignore").read().replace("\r", "\n")
        mo = None
        for mo in RE_SELF.finditer(txt):
            pass                      # 마지막(= 최종 완료) 기록을 쓴다
        if mo:
            n = int(mo.group(2))
            sec = float(mo.group(3)) if mo.group(3) else float(mo.group(4)) * 60
            if n:
                prot[meth] = [n, int(round(sec)), 1]
    return prot, swap


def table_E():
    prot, swap = _collect()

    print(f"\n=== E. 보호본 생성 시간 ({DS}) ===", flush=True)
    print(f"{'조건':16s} {'측정 장수':>9s} {'총 초':>8s} {'장당(s)':>9s} {'200장 환산':>11s}  자원", flush=True)
    rows = []
    for c in CONDS:
        if c not in prot:
            print(f"{NAME[c]:16s} {'기록 없음':>9s}", flush=True)
            continue
        n, sec, k = prot[c]
        per = sec / n
        dev = DEVICE.get(c, LOCAL)
        rows.append([c, NAME[c], n, sec, f"{per:.2f}", f"{per*200/60:.1f}", k, dev])
        print(f"{NAME[c]:16s} {n:9d} {sec:8d} {per:9.2f} {per*200/60:9.1f}분  {dev}", flush=True)
    write_csv("E_protection_time",
              ["cond", "name", "n_measured", "total_sec", "sec_per_image",
               "min_per_200", "n_records", "device"], rows)
    print("  주의 1: Ours 는 Blackwell, 나머지는 로컬 A6000 에서 쟀다. 자원이 달라 장당 시간을", flush=True)
    print("          그대로 가로 비교하면 안 된다. 표에 자원을 함께 싣는다.", flush=True)
    print("  주의 2: 여러 차례로 나뉜 실행을 sum(sec)/sum(n) 으로 합쳤다.", flush=True)

    print(f"\n=== G. 참고: 스왑 합성 시간 (조건 전체 누적, {DS}) ===", flush=True)
    rows_g = []
    for m in MODELS:
        if m not in swap:
            continue
        n, sec, k = swap[m]
        rows_g.append([m, n, sec, f"{sec/n:.2f}", k])
        print(f"{m:10s} {n:6d}장 {sec:8d}초  장당 {sec/n:7.2f}초", flush=True)
    write_csv("G_swap_time", ["model", "n_measured", "total_sec", "sec_per_image", "n_records"], rows_g)


if __name__ == "__main__":
    t0 = time.time()
    table_E()          # 로그 파싱이라 가장 빠르다
    table_A()
    table_B()
    table_CD()
    print(f"\nSCORE_ALL_DONE {DS}  ({(time.time()-t0)/60:.1f}분)", flush=True)
