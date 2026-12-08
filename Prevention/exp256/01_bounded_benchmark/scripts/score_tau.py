# -*- coding: utf-8 -*-
"""tau 스윕 채점 — 스왑이 필요 없는 지표만. 사용: score_tau.py [TAG ...]

핵심 질문은 하나다: tau 를 달성 가능한 수준으로 낮추면 ‖δ‖₂ 항이 실제로 작동해
섭동이 줄어드는가. 그래서 '달성률'과 'L2' 를 같은 표에 나란히 둔다.
"""
import os, sys, json, glob, math
import numpy as np
from PIL import Image
import cv2
from skimage.metrics import structural_similarity as ssim_fn

E = "/data2/deepfake/exp256"
SRC = f"{E}/pilot/src256"
TAGS = sys.argv[1:] or sorted(os.path.basename(d) for d in glob.glob(f"{E}/tau/*") if os.path.isdir(d))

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

def hf_ratio(d):
    """섭동 에너지 중 고주파 비중. 클수록 알갱이처럼 보인다."""
    g = d.mean(2)
    F = np.fft.fftshift(np.abs(np.fft.fft2(g)) ** 2)
    h, w = g.shape; cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt(((y - cy) / cy) ** 2 + ((x - cx) / cx) ** 2)
    return float(F[r > 0.5].sum() / max(F.sum(), 1e-12))

print(f"{'TAG':5s} {'tau_v':>6s} {'tau_i':>6s} {'n':>3s} {'달성률':>7s} "
      f"{'s_vae':>7s} {'s_id':>7s} {'L2':>6s} {'|d|':>6s} {'Linf':>5s} "
      f"{'MSE':>9s} {'PSNR':>6s} {'SSIM':>7s} {'LPIPS':>7s} {'고주파':>7s}")
rows = []
for tag in TAGS:
    js = sorted(glob.glob(f"{E}/tau/{tag}/*.json"))
    # 비교군(FaceShield/Initiative/...)은 우리 공격이 만든 게 아니라 JSON 이 없다.
    # 그 경우 s_vae/s_id/달성률/L2 는 정의되지 않으므로 공란으로 두고 화질만 낸다.
    is_ours = bool(js)
    if not js:
        js = sorted(glob.glob(f"{E}/tau/{tag}/*.png"))
        if not js:
            continue
        recs = []
    else:
        recs = [json.load(open(f)) for f in js]
    # tau 는 로그에서 읽는다 (JSON 에 안 들어 있다)
    tv = ti = float("nan")
    log = f"{E}/logs/tau_{tag}.log"
    if os.path.exists(log):
        for line in open(log, errors="ignore"):
            if "tau_vae" in line and "tau_id" in line:
                break
    drv = f"{E}/logs/tau_driver.log"
    if os.path.exists(drv):
        for line in open(drv, errors="ignore"):
            if line.startswith(f"[tau] {tag} 시작"):
                p = line.split()
                tv = float(p[3].split("=")[1]); ti = float(p[4].split("=")[1])
    if is_ours:
        sv = np.array([r["s_vae"] for r in recs]); si = np.array([r["s_id"] for r in recs])
        viol = np.array([r["viol"] for r in recs])
        reach = float((viol <= 1e-6).mean())
        L2 = np.array([r["L2"] for r in recs])
    else:
        sv = si = L2 = np.array([np.nan]); reach = float("nan")
    M, LI, S, LP, HF = [], [], [], [], []
    for f in js:
        sid = os.path.basename(f).rsplit(".", 1)[0]
        p = f"{E}/tau/{tag}/{sid}.png"
        if not os.path.exists(p):
            continue
        a = np.asarray(Image.open(f"{SRC}/{sid}.png").convert("RGB"), np.float32) / 255.
        b = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.
        d = np.abs(a - b) * 255
        M.append(d.mean()); LI.append(d.max())
        S.append(float(ssim_fn(a, b, channel_axis=2, data_range=1.0)))
        LP.append(lpips_fn(a, b)); HF.append(hf_ratio(d))
    mse = float(np.mean([((np.asarray(Image.open(f"{SRC}/{os.path.basename(f).rsplit('.',1)[0]}.png").convert("RGB"), np.float32)/255.
                          - np.asarray(Image.open(f"{E}/tau/{tag}/{os.path.basename(f).rsplit('.',1)[0]}.png").convert("RGB"), np.float32)/255.)**2).mean()
                         for f in js]))
    psnr = 10 * math.log10(1 / max(mse, 1e-12))
    print(f"{tag:5s} {tv:6.2f} {ti:6.2f} {len(js):3d} {reach*100:6.0f}% "
          f"{sv.mean():7.3f} {si.mean():7.3f} {L2.mean():6.2f} {np.mean(M):6.2f} {np.mean(LI):5.1f} "
          f"{mse:9.6f} {psnr:6.2f} {np.mean(S):7.4f} {np.mean(LP):7.4f} {np.mean(HF):7.3f}")
    rows.append(dict(tag=tag, tau_vae=tv, tau_id=ti, n=len(js), reach=reach,
                     s_vae=float(sv.mean()), s_id=float(si.mean()), L2=float(L2.mean()),
                     mean_abs=float(np.mean(M)), psnr=psnr, ssim=float(np.mean(S)),
                     mse=mse, lpips=float(np.mean(LP)), hf=float(np.mean(HF))))
os.makedirs(f"{E}/results", exist_ok=True)
json.dump(rows, open(f"{E}/results/tau_sweep_quality.json", "w"), indent=1, ensure_ascii=False)

base = next((r for r in rows if r["tag"] == "T0"), None)
if base and len(rows) > 1:
    print(f"\n--- T0(현행) 대비 증감 ---")
    print(f"{'TAG':5s} {'달성률':>8s} {'L2':>9s} {'PSNR':>9s} {'SSIM':>9s} {'LPIPS':>10s}")
    for r in rows:
        if r["tag"] == "T0":
            continue
        print(f"{r['tag']:5s} {(r['reach']-base['reach'])*100:+7.0f}%p "
              f"{(r['L2']/base['L2']-1)*100:+8.1f}% {r['psnr']-base['psnr']:+8.2f}dB "
              f"{r['ssim']-base['ssim']:+9.4f} {(r['lpips']/base['lpips']-1)*100:+9.1f}%")

print(f"\n달성률 = viol==0 인 이미지 비율. 이 값이 0% 면 ‖δ‖₂ 항이 한 번도 작동하지 않은 것이다.")
print(f"-> results/tau_sweep_quality.json")
