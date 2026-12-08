# -*- coding: utf-8 -*-
"""Bounded CW + irse2(이중 전처리) + EOT - 앙상블 설계 절제 파일럿용.

attack_eps_pilot.py 에 G4 의 두 요소를 이식했다. 예산은 그대로 유지한다.

  irse2 : 같은 IRSE-101 가중치(md5 b336459a)를 두 전처리로 통과시켜 별개 항으로 쓴다.
          - ImageNet 정규화 -> 112 nearest   (FaceShield / DiffFace 규약, 기존 항)
          - 전체이미지 [-1,1] -> 112 nearest (SimSwap 규약, 신규 항)
          attack_ensemble_enc_local.py 의 irse_embed / net_embed 를 그대로 옮긴 것.
  EOT   : 매 스텝 랜덤 리사이즈 왕복(저주파) 뷰 K개를 만들어 ID 유사도를 평균한다.
          고주파에만 기대는 해를 배제해 전이성을 높인다.
          attack_ensemble.py 의 EOTTransform 과 동일 (k=4, min_scale=0.25).

  s_id = max(s_irse_imn, s_irse_ss, s_r50)  ... 각 항은 EOT 뷰 평균

glint360k 는 넣지 않는다 - w600k_r50 과 같은 insightface 계열이라 중복이 크다.


  --eps        Linf 예산 (/255 단위, 기본 8.0)
  --sids_file  처리할 sid 목록 파일 (한 줄에 하나)
  --eot_k      EOT 뷰 수 (1 이면 EOT 끔, 기본 4)
  --eot_min    EOT 최소 스케일 (기본 0.25)
  --no_irse2   이중 전처리를 끄고 ImageNet 항만 쓴다 (절제용)
  --r50_only   신원 항을 w600k_r50 단독으로 한다 (IRSE 전부 제외, 절제용)
  --c_vae      VAE 힌지 가중치 (기본 200)
  --c_id       ID 힌지 가중치 (기본 200)

  loss = ||delta||_2 + c_vae * h_vae + c_id * h_id

  ※ 확정 설정은 기본값 c_vae = c_id = 200 이다. c_vae 인상은 실험으로 기각했다
    (2026-09-10, n=9): c_vae=600 은 전체 CIDR 0.252 -> 0.240, 평가백본 전이도
    0.812 -> 0.870 으로 둘 다 악화. VAE 힌지를 되돌리면 ID 전이성을 잃는다.
    eps=8/255 에서 두 제약은 제로섬이며, 어느 쪽으로 가중치를 옮겨도 총합은
    나빠진다.

Ensemble of:
  - Qwen-Image-Edit-2511 VAE (tau_vae = 0.10)
  - ArcFace IRSE-101 + WebFace600K IR-50 (w600k_r50) (tau_id = -0.50)
Optimization:
  - delta = (eps/255.0) * tanh(w)
  - Adam(lr=0.01), 200 steps
  - Minimum constraint violation tracking with fallback
Supports sharding across GPUs via --shard and --num_shards.
"""

import os, sys, math, time, json, argparse, glob, random
import numpy as np
from PIL import Image
import cv2
from skimage import transform as trans
try:
    from tqdm import tqdm
except ImportError:                      # tqdm 이 없는 환경(Blackwell instantid)에서는 진행바 없이 동작
    def tqdm(it, **kw):
        return it

import torch
import torch.nn as nn
import torch.nn.functional as F

# # Add InstantID and SimSwap paths dynamically
for p in [
    "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap",
    "/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap",
    "/home/deepfake/Proactive_Defense/InstantID-faceswap",
    "/home/deepfake/Proactive_Defense/SimSwap",
]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from differentiable_arcface import DifferentiableArcFace
from diffusers import AutoencoderKLQwenImage
from insightface.app import FaceAnalysis

def find_first_existing(paths, desc="path"):
    for p in paths:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not find any existing path for {desc} among {paths}")

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

def eot_views(xp, k, min_scale):
    """랜덤 리사이즈 왕복으로 저주파 뷰 k개를 만든다 (원본 1개 포함).

    attack_ensemble.py 의 EOTTransform 과 동일한 구현.
    """
    if k <= 1:
        return [xp]
    H, W = xp.shape[-2:]
    views = [xp]
    for _ in range(k - 1):
        sc = random.uniform(min_scale, 1.0)
        h2 = max(32, int(H * sc))
        w2 = max(32, int(W * sc))
        views.append(F.interpolate(
            F.interpolate(xp, size=(h2, w2), mode="bilinear", align_corners=False),
            size=(H, W), mode="bilinear", align_corners=False))
    return views


def arcface_mask(kps, Lh, Lw):
    tf = trans.SimilarityTransform()
    tf.estimate(kps.astype(np.float32), ARCFACE_DST)
    Minv = np.linalg.inv(tf.params)
    t = np.linspace(0, 2 * np.pi, 240)
    tpl = np.stack([56 + 52 * np.cos(t), 60 + 60 * np.sin(t)], 1).astype(np.float32)
    poly = (Minv @ np.concatenate([tpl, np.ones((len(tpl), 1), np.float32)], 1).T).T[:, :2]
    poly_latent = (poly / 8.0).astype(np.int32)
    mask = np.zeros((Lh, Lw), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_latent], 1)
    return mask.astype(bool)

# ── 데이터셋 정의 (2026-09-18) ────────────────────────────────────────────
#   소스 = CelebA-HQ 앞 SRC_N 장,  타깃 = CelebA-HQ 뒤 TGT_N 장
SRC_N, TGT_N, CELEBA_TOTAL = 100, 100, 30000
def source_ids():  return [f"img{i:08d}" for i in range(SRC_N)]
def target_ids():  return [f"img{i:08d}" for i in range(CELEBA_TOTAL - TGT_N, CELEBA_TOTAL)]

def parse_test_files(mapping_path):
    with open(mapping_path) as f:
        lines = f.readlines()[1:]
    test_files = []
    for l in lines:
        parts = l.split()
        if len(parts) >= 3:
            idx = int(parts[0])
            orig = int(parts[1]) + 1
            if orig >= 182638:
                test_files.append(f"img{idx:08d}")
    return sorted(test_files)

def get_face_landmarks(app, bgr):
    # Try det_sizes (512, 640, 1024) to ensure robust detection
    H, W = bgr.shape[:2]
    for dsize in [(512, 512), (640, 640), (1024, 1024)]:
        app.det_model.det_size = dsize
        faces = app.get(bgr)
        if len(faces) > 0:
            faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)
            kps = faces[0].kps.astype(np.float32)
            det_score = float(faces[0].det_score) if hasattr(faces[0], "det_score") else 1.0
            return kps, det_score

    # Fallback to center prior
    default_kps = np.array([
        [W * 0.35, H * 0.45],
        [W * 0.65, H * 0.45],
        [W * 0.50, H * 0.60],
        [W * 0.40, H * 0.75],
        [W * 0.60, H * 0.75]
    ], dtype=np.float32)
    return default_kps, 0.0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--tau_vae", type=float, default=0.10)
    parser.add_argument("--tau_id", type=float, default=-0.50)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--mapping_path", type=str, default=None)
    parser.add_argument("--src_img_dir", type=str, default=None)
    parser.add_argument("--irse_ckpt", type=str, default=None)
    parser.add_argument("--r50_onnx", type=str, default=None)
    parser.add_argument("--antelope_root", type=str, default=None)
    parser.add_argument("--eps", type=float, default=8.0,
                        help="Linf budget in /255 units (default 8.0 = 원본과 동일)")
    parser.add_argument("--sids_file", type=str, default=None,
                        help="처리할 sid 목록 파일. 주면 샤딩을 건너뛴다.")
    parser.add_argument("--eot_k", type=int, default=4, help="EOT 뷰 수 (1이면 끔)")
    parser.add_argument("--eot_min", type=float, default=0.25, help="EOT 최소 스케일")
    parser.add_argument("--r50_only", action="store_true",
                        help="[절제] 신원 항을 w600k_r50 단독으로 한다 (IRSE 계열 전부 제외)")
    parser.add_argument("--irse_only", action="store_true",
                        help="[절제] 신원 항을 IRSE-101(ImageNet 전처리 1개) 단독으로 한다 (r50·IRSE2·g360 제외)")
    parser.add_argument("--no_irse2", action="store_true",
                        help="IRSE 이중 전처리를 끄고 ImageNet 항만 사용")
    parser.add_argument("--bsearch", type=int, default=0,
                        help="c 이진탐색 라운드 수 (0 이면 끔). 원조 C&W 방식")
    parser.add_argument("--c_init", type=float, default=200.0,
                        help="이진탐색 시작 c")
    parser.add_argument("--c_vae", type=float, default=200.0,
                        help="VAE 힌지 가중치 (기본 200 = ID와 동등)")
    parser.add_argument("--c_id", type=float, default=200.0,
                        help="ID 힌지 가중치 (기본 200)")
    parser.add_argument("--eot_vae", action="store_true",
                        help="VAE 항에도 EOT 적용 (dual EOT). VAE 인코딩이 K배라 느리다")
    parser.add_argument("--eot_vae_k", type=int, default=0,
                        help="VAE EOT 뷰 수 (0이면 --eot_k 를 따름)")
    parser.add_argument("--g360", type=str, default=None,
                        help="glint360k_r100 .pth 경로. 주면 ID 3항 max 에 추가")
    parser.add_argument("--reverse", action="store_true", help="Process image list in reverse order")
    args = parser.parse_args()

    dev = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    if args.out_dir is None:
        if os.path.exists("/data2/deepfake"):
            args.out_dir = "/data2/deepfake/fsbench/prot/celebahq_test2824_cw8"
        else:
            args.out_dir = "/home/deepfake/fsbench/prot/celebahq_test2824_cw8"
    os.makedirs(args.out_dir, exist_ok=True)

    mapping_path = args.mapping_path or find_first_existing([
        "/data2/FaceDataset/CelebA_HQ/CelebA-HQ-to-CelebA-mapping.txt",
        "/data1/CelebA_HQ/CelebA-HQ-to-CelebA-mapping.txt",
    ], "mapping_path")

    src_img_dir = args.src_img_dir or find_first_existing([
        "/data2/FaceDataset/CelebA_HQ/1024",
        "/data1/CelebA_HQ/1024",
    ], "src_img_dir")

    irse_ckpt = args.irse_ckpt or find_first_existing([
        "/data2/deepfake/irse101.tar",
        "/tmp/irse101.tar",
    ], "irse_ckpt")

    r50_onnx = args.r50_onnx or find_first_existing([
        "/data2/deepfake/arcface_w600k_r50.onnx",
        "/tmp/arcface_w600k_r50.onnx",
    ], "r50_onnx")

    antelope_root = args.antelope_root or find_first_existing([
        "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap",
        "/home/deepfake/Proactive_Defense/InstantID-faceswap",
    ], "antelope_root")

    if args.sids_file:
        with open(args.sids_file) as f:
            all_test_sids = [l.strip() for l in f if l.strip()]
        print(f"[GPU {args.gpu}] sid 목록 {len(all_test_sids)}개를 {args.sids_file} 에서 읽음", flush=True)
    else:
        # ------------------------------------------------------------------
        # [2026-09-18] 데이터셋 재정의
        #   소스 : CelebA-HQ 앞  100장  img00000000 ~ img00000099   (여기서 처리)
        #   타깃 : CelebA-HQ 뒤  100장  img00029900 ~ img00029999   (스왑 단계에서 사용)
        #   페어 : i 번째 소스 <-> i 번째 타깃 으로 1:1 대응
        #   검출 : 양쪽 100장 모두 antelopev2 검출 성공 (실패 0, 2026-09-18 확인)
        #
        # 구 설정 — CelebA 원본 인덱스 182638 이상인 테스트 분할 2,824장
        # all_test_sids = parse_test_files(mapping_path)
        # ------------------------------------------------------------------
        all_test_sids = [f"img{i:08d}" for i in range(SRC_N)]

    # Sharding (sids_file 을 주면 목록 전체를 그대로 쓴다)
    shard_sids = (all_test_sids if args.sids_file
                  else all_test_sids[args.shard::args.num_shards])
    if args.reverse:
        shard_sids = shard_sids[::-1]
    if args.limit > 0:
        shard_sids = shard_sids[:args.limit]

    print(f"[GPU {args.gpu}] Shard {args.shard}/{args.num_shards} (reverse={args.reverse}): Total {len(shard_sids)} images to process.", flush=True)

    # 1. Load VAE
    print(f"[GPU {args.gpu}] Loading Qwen VAE...", flush=True)
    vae = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    vae.requires_grad_(False)

    # 2. Load IRSE-101
    print(f"[GPU {args.gpu}] Loading IRSE-101 from {irse_ckpt}...", flush=True)
    irse = torch.load(irse_ckpt, map_location=dev, weights_only=False).eval()
    irse.requires_grad_(False)
    _IMN_M = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    _IMN_S = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def irse_embed(xp):
        # FaceShield / DiffFace 규약: ImageNet 정규화 -> nearest 112
        return irse(F.interpolate((xp - _IMN_M) / _IMN_S, size=(112, 112), mode="nearest").contiguous()).flatten(1)

    def irse_embed_ss(xp):
        # SimSwap 규약: 전체이미지 [-1,1] -> nearest 112 (attack_ensemble_enc_local.net_embed)
        return irse(F.interpolate(xp * 2 - 1, size=(112, 112), mode="nearest").contiguous()).flatten(1)

    # 3. Load w600k_r50
    print(f"[GPU {args.gpu}] Loading w600k_r50 from {r50_onnx}...", flush=True)
    r50 = DifferentiableArcFace(r50_onnx, dev)

    # 3b. glint360k_r100 (선택) - DiffSwap/Face-Adapter 계열 대응
    g360 = None
    if args.g360:
        sys.path.insert(0, os.path.dirname(args.g360))
        from backbones import get_model as _gm
        g360 = _gm("r100", dropout=0.0, fp16=False, num_features=512)
        _miss, _unexp = g360.load_state_dict(torch.load(args.g360, map_location="cpu"),
                                             strict=False)
        g360 = g360.eval().to(dev)
        g360.requires_grad_(False)
        print(f"[GPU {args.gpu}] glint360k loaded (missing={len(_miss)} unexpected={len(_unexp)})",
              flush=True)

    def g360_embed(xp, kps, theta):
        # DiffSwap 원본 전처리: ArcFace 정렬 크롭 -> bicubic 112 -> [-1,1]
        a = r50.align(xp * 255.0, kps, theta) / 255.0
        a = F.interpolate(a, (112, 112), mode="bicubic")
        return g360(a * 2.0 - 1.0).flatten(1)

    # 4. Face detector for clean images
    app = FaceAnalysis(name="antelopev2", root=antelope_root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(512, 512))
    app.det_model.det_thresh = 0.05

    def venc(t):
        return vae.encode((t * 2.0 - 1.0).unsqueeze(2)).latent_dist.mode()

    processed_count = 0
    start_time = time.time()

    pbar = tqdm(shard_sids, desc=f"GPU{args.gpu} images", unit="img",
                dynamic_ncols=True, mininterval=2.0)
    for idx, sid in enumerate(pbar):
        out_png = f"{args.out_dir}/{sid}.png"
        out_json = f"{args.out_dir}/{sid}.json"

        if os.path.exists(out_png) and os.path.exists(out_json):
            continue

        # [2026-09-29] PNG 를 먼저 찾는다.
        #   기존에는 .jpeg 만 읽어, 저해상도 실험에서 소스를 JPEG 로 재인코딩해 넣었고
        #   그 압축 손실(최대 4/255)이 섭동 위에 얹혀 PNG 원본 기준 Linf 가 예산을 넘었다.
        #   1024 실험은 원본이 .jpeg 라 동작이 그대로 유지된다.
        src_path = None
        for _ext in (".png", ".jpeg", ".jpg"):
            _cand = f"{src_img_dir}/{sid}{_ext}"
            if os.path.exists(_cand):
                src_path = _cand
                break
        if src_path is None:
            print(f"[GPU {args.gpu}] Missing file: {src_img_dir}/{sid}.(png|jpeg|jpg)", flush=True)
            continue

        # Load clean image
        img = Image.open(src_path).convert("RGB")
        W, H = img.size
        im_bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        kps, det_score = get_face_landmarks(app, im_bgr)
        theta = r50._theta(kps, W, H)

        # 1024x1024 tensor [0, 1]
        x0 = torch.from_numpy(np.array(img, dtype="float32") / 255.0).permute(2, 0, 1)[None].to(dev)

        # Face mask for VAE latent (128x128)
        Lh, Lw = H // 8, W // 8
        m_face = torch.from_numpy(arcface_mask(kps, Lh, Lw)).to(dev)
        if m_face.sum() == 0:
            m_face = torch.ones((Lh, Lw), dtype=torch.bool, device=dev)

        # Extract clean targets
        with torch.no_grad():
            z0 = venc(x0).detach()
            phi = z0[:, :, 0].permute(0, 2, 3, 1)[:, m_face].flatten(1)
            e0_irse = irse_embed(x0).detach()
            e0_irse_ss = irse_embed_ss(x0).detach()
            e0_r50 = r50.embed(x0 * 255.0, kps, theta).detach()
            e0_g360 = g360_embed(x0, kps, theta).detach() if g360 is not None else None

        # 원조 C&W 의 c 이진탐색. 라운드마다 새로 초기화하고, 제약을 만족시키는
        # 가장 작은 c 를 찾아간다. best 는 라운드를 가로질러 유지한다.
        # bsearch=0 이면 기존 동작(단일 라운드, c 고정)과 동일하다.
        best_viol = float("inf")
        best_cost = float("inf")
        best_x_adv = None
        best_stats = {}
        n_round = max(1, args.bsearch)
        c_lo, c_hi = 0.0, float("inf")
        c_cur = args.c_init if args.bsearch else args.c_vae
        c_hist = []

        for rnd in range(n_round):
            w = (torch.randn_like(x0) * 0.255).requires_grad_(True)
            opt = torch.optim.Adam([w], lr=args.lr)
            round_feasible = False
            sbar = tqdm(range(args.steps), desc=f"  {sid} r{rnd} c={c_cur:.0f}", unit="step",
                        leave=False, dynamic_ncols=True, mininterval=1.0)
            for step in sbar:
                opt.zero_grad(set_to_none=True)
                delta = (args.eps / 255.0) * torch.tanh(w)
                x_adv = (x0 + delta).clamp(0.0, 1.0)

                # VAE cosine similarity on face region
                if args.eot_vae:
                    vk = args.eot_vae_k or args.eot_k
                    vviews = eot_views(x_adv, vk, args.eot_min)
                    s_v = sum(F.cosine_similarity(
                        venc(v)[:, :, 0].permute(0, 2, 3, 1)[:, m_face].flatten(1),
                        phi).mean() for v in vviews) / len(vviews)
                else:
                    z_adv = venc(x_adv)
                    phi_adv = z_adv[:, :, 0].permute(0, 2, 3, 1)[:, m_face].flatten(1)
                    s_v = F.cosine_similarity(phi_adv, phi).mean()

                # ID cosine similarities - 각 항을 EOT 저주파 뷰 K개에 대해 평균
                views = eot_views(x_adv, args.eot_k, args.eot_min)
                kv = len(views)
                s_i = sum(F.cosine_similarity(irse_embed(v).float(),
                                              e0_irse.float()).mean() for v in views) / kv
                # [절제 2026-09-19] --irse_only : r50 은 기록용으로만 계산(기울기 없음)
                with torch.set_grad_enabled(not args.irse_only):
                    s_r = sum(F.cosine_similarity(r50.embed(v * 255.0, kps, theta).float().flatten(1),
                                                  e0_r50.float().flatten(1)).mean() for v in views) / kv
                # [절제 2026-09-18] --r50_only : 신원 항을 r50 단독으로
                if args.irse_only:
                    s_id = s_i
                else:
                    s_id = s_r if args.r50_only else torch.maximum(s_i, s_r)
                if (not args.r50_only) and (not args.irse_only) and (not args.no_irse2):
                    s_n = sum(F.cosine_similarity(irse_embed_ss(v).float(),
                                                  e0_irse_ss.float()).mean() for v in views) / kv
                    s_id = torch.maximum(s_id, s_n)
                else:
                    s_n = torch.zeros((), device=dev)
                if g360 is not None and not args.r50_only and not args.irse_only:
                    s_g = sum(F.cosine_similarity(g360_embed(v, kps, theta).float(),
                                                  e0_g360.float()).mean() for v in views) / kv
                    s_id = torch.maximum(s_id, s_g)
                else:
                    s_g = torch.zeros((), device=dev)

                cost = delta.flatten().norm(p=2)
                h_vae = torch.clamp(s_v - args.tau_vae, min=-0.05)
                h_id = torch.clamp(s_id - args.tau_id, min=-0.05)
                loss = cost + c_cur * h_vae + c_cur * h_id

                loss.backward()
                opt.step()

                # Track best iterate
                cur_viol = max(float(s_v.item() - args.tau_vae), float(s_id.item() - args.tau_id), 0.0)
                cur_cost = float(cost.item())
                if cur_viol <= 1e-6:
                    round_feasible = True
                if step % 10 == 0 or step == args.steps - 1:
                    getattr(sbar,'set_postfix',lambda **k: None)(vae=f"{s_v.item():.3f}", id=f"{s_id.item():.3f}",
                                     viol=f"{cur_viol:.3f}", best=f"{best_viol:.3f}")

                # Update best iterate: prefer lower constraint violation; if tied at 0, prefer lower L2 cost
                if (cur_viol < best_viol - 1e-5) or (abs(cur_viol - best_viol) <= 1e-5 and cur_cost < best_cost):
                    best_viol = cur_viol
                    best_cost = cur_cost
                    best_x_adv = x_adv.detach().clone()
                    best_stats = {
                        "step": step,
                        "viol": cur_viol,
                        "s_vae": float(s_v.item()),
                        "s_irse": float(s_i.item()),
                        "s_net": float(s_n.item()),
                        "s_g360": float(s_g.item()),
                        "s_r50": float(s_r.item()),
                        "s_id": float(s_id.item()),
                        "L2": cur_cost,
                        "c": c_cur,
                        "round": rnd
                    }

            c_hist.append((round(c_cur, 2), round_feasible))
            if args.bsearch:
                # bounded 체제에서는 c 를 키워도 eps 한계를 넘지 못한다. 그래서 상향 탐색을
                # 하지 않고 c_init 을 상한으로 둔다. 실패한 이미지는 같은 c 로 재시도하며,
                # best-iterate 추적이 위반이 가장 작은 해를 유지한다.
                if round_feasible:          # 성공 -> c 를 낮춰 더 작은 delta 를 노린다
                    c_hi = min(c_hi, c_cur); c_cur = (c_lo + c_hi) / 2
                else:                       # 실패 -> 하한을 올리되 c_init 위로는 가지 않는다
                    c_lo = max(c_lo, c_cur)
                    c_cur = (c_lo + c_hi) / 2 if c_hi < float("inf") else args.c_init

        # Save protected image
        adv_np = (best_x_adv[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        clean_np = np.asarray(img)

        # Quality metrics
        linf = float(np.max(np.abs(clean_np.astype(float) - adv_np.astype(float))))
        mse = float(np.mean((clean_np.astype(float) - adv_np.astype(float)) ** 2))
        psnr = 10.0 * math.log10(255.0 ** 2 / max(mse, 1e-10))

        # [2026-09-29] 예산 초과 감시: 저장 직전 화소 기준으로 확인한다.
        #   clean_np 는 실제로 읽은 소스이므로, 이 값이 eps 를 넘으면 파이프라인 문제다.
        if linf > args.eps + 0.5:
            print(f"[GPU {args.gpu}] 경고 {sid}: Linf {linf:.1f} > 예산 {args.eps} "
                  f"(소스 {os.path.basename(src_path)})", flush=True)

        best_stats.update({
            "sid": sid,
            "Linf": linf,
            "PSNR": psnr,
            "det_score": det_score,
            "W": W,
            "H": H
        })

        # Atomic write image and json
        tmp_png = f"{out_png}.tmp.png"
        tmp_json = f"{out_json}.tmp.json"
        Image.fromarray(adv_np).save(tmp_png)
        with open(tmp_json, "w") as f:
            json.dump(best_stats, f, indent=2)
        os.replace(tmp_png, out_png)
        os.replace(tmp_json, out_json)

        processed_count += 1
        getattr(pbar,'set_postfix',lambda **k: None)(done=processed_count, PSNR=f"{psnr:.2f}",
                         vae=f"{best_stats['s_vae']:.3f}", id=f"{best_stats['s_id']:.3f}")

    print(f"[GPU {args.gpu}] Finished! Total processed: {processed_count} images.", flush=True)

if __name__ == "__main__":
    main()
