# -*- coding: utf-8 -*-
"""실험 1.1 — 보호 이미지 화질 (112장 공통 평가셋, 1024 기준).

원본 소스(sources_celebahq, 1024) vs 방어별 보호 소스.
  PSNR↑ / SSIM↑ / LPIPS(alex)↓ : 쌍별 평균
  FID↓                         : 원본 112장 집합 vs 보호본 112장 집합 (pytorch-fid Inception)
  L∞ (/255)                    : 예산 확인용 (중앙값·최댓값)

512 로 생성된 보호본(FaceShield 원설정)은 1024 로 bilinear 업샘플해 비교하고 표에
원본 해상도를 적는다. 이 행은 섭동이 아니라 해상도 손실(업샘플로 잃은 고주파)이
지배해 화질이 크게 나쁘게 나온다(스모크 3장: PSNR 31.4, Linf 210+). 공정 비교는
1024 로 재생성한 FaceShield-1024 행으로 한다.

주의: FID 는 표본 수에 민감하다. n=112 < 2048(특징 차원)이라 공분산이 계수 부족이며
분산이 크다. 방어 간 순위 참고용으로만 쓴다.

사용 (frscore env: lpips, pytorch-fid, skimage 보유):
  /data2/cache/pipeline/envs/frscore/bin/python evaluate_quality_112.py
  ... --limit 3   (스모크 테스트)
"""

import os, glob, csv, argparse

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
from PIL import Image
from scipy import linalg
from skimage.metrics import structural_similarity as ssim_fn
import lpips
from pytorch_fid.inception import InceptionV3

SRC = "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq"
IDS_FROM = "/data2/deepfake/g4_full"          # 112장 평가셋 sid 목록의 기준
OUT_CSV = "/data2/deepfake/DeepFake_Prevention/Prevention/paper/results/table_1_1_quality_112.csv"

DEFENSES = [
    ("Initiative", "/data2/deepfake/base1024_fix/init"),
    ("CMUA", "/data2/deepfake/base1024_fix/cmua"),
    ("Anti-Forgery", "/data2/deepfake/base1024_fix/anti"),
    ("DF-RAP", "/data2/deepfake/protected_m15/dfrap"),
    ("FaceShield-512", "/data2/deepfake/protected_m15/faceshield"),
    ("FaceShield-1024", "/data2/deepfake/protected_m15_1024/faceshield"),
    ("FaceShield-1024@8", "/data2/deepfake/protected_m15_1024/faceshield_e8"),
    ("FaceShield-1024@24(match)", "/data2/deepfake/protected_m15_1024/faceshield_match"),
    ("Ours", "/data2/deepfake/final112_prot"),
]
RES = 1024


def load01(path):
    """[0,1] float32 HxWx3 at RES, and the native (w, h)."""
    im = Image.open(path).convert("RGB")
    native = im.size
    if native != (RES, RES):
        im = im.resize((RES, RES), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0, native


def to_tensor(a):
    return torch.from_numpy(a).permute(2, 0, 1)[None]


def frechet(mu1, s1, mu2, s2, eps=1e-6):
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    covmean = np.real(covmean)       # n < dim 이라 생기는 미소 허수부 제거
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2.0 * np.trace(covmean))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="스모크 테스트용 장수 제한")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    ids = sorted(os.path.splitext(os.path.basename(p))[0]
                 for p in glob.glob(os.path.join(IDS_FROM, "*.png")))
    if args.limit:
        ids = ids[:args.limit]
    print(f"평가 대상 {len(ids)}장", flush=True)

    lp = lpips.LPIPS(net="alex", verbose=False).eval()
    inc = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval()

    def inception_feat(t01):
        with torch.no_grad():
            return inc(t01)[0].squeeze(-1).squeeze(-1).numpy()

    src, src_feats = {}, []
    for i in ids:
        a, _ = load01(os.path.join(SRC, i + ".png"))
        src[i] = a
        src_feats.append(inception_feat(to_tensor(a)))
    src_feats = np.concatenate(src_feats, 0)
    mu_s, sig_s = src_feats.mean(0), np.cov(src_feats, rowvar=False)

    rows = []
    for name, d in DEFENSES:
        psnr, ssim, lpv, linf, feats, natives = [], [], [], [], [], set()
        for i in ids:
            p = os.path.join(d, i + ".png")
            if not os.path.exists(p):
                continue
            b, native = load01(p)
            natives.add(native)
            a = src[i]
            mse = float(((a - b) ** 2).mean())
            psnr.append(99.0 if mse == 0 else 10.0 * np.log10(1.0 / mse))
            ssim.append(float(ssim_fn(a, b, channel_axis=2, data_range=1.0)))
            with torch.no_grad():
                lpv.append(float(lp(to_tensor(a) * 2 - 1, to_tensor(b) * 2 - 1).item()))
            linf.append(int(np.round(np.abs(a - b).max() * 255)))
            feats.append(inception_feat(to_tensor(b)))
        n = len(psnr)
        if n < 2:
            print(f"{name:16s} 채점 가능 {n}장 - 건너뜀", flush=True)
            continue
        feats = np.concatenate(feats, 0)
        try:
            fid = frechet(mu_s, sig_s, feats.mean(0), np.cov(feats, rowvar=False))
        except Exception as e:
            print(f"  [{name}] FID 계산 실패: {e}", flush=True)
            fid = float("nan")
        res = "x".join(str(v) for v in sorted({s[0] for s in natives}))
        row = {"method": name, "n": n, "native_res": res,
               "FID": round(fid, 3), "PSNR": round(float(np.mean(psnr)), 3),
               "SSIM": round(float(np.mean(ssim)), 4), "LPIPS": round(float(np.mean(lpv)), 4),
               "Linf_median": int(np.median(linf)), "Linf_max": int(np.max(linf))}
        rows.append(row)
        print(f"{name:16s} n={n:3d} res={res:>5s}  FID {row['FID']:8.3f}  PSNR {row['PSNR']:6.2f}  "
              f"SSIM {row['SSIM']:.4f}  LPIPS {row['LPIPS']:.4f}  "
              f"Linf 중앙 {row['Linf_median']} / 최대 {row['Linf_max']}", flush=True)

    if not args.limit:
        os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n저장: {OUT_CSV}")
    print("주의: FID 는 n=112 에서 분산이 크다. 순위 참고용.")


if __name__ == "__main__":
    main()
