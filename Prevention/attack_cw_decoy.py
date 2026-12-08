# -*- coding: utf-8 -*-
"""무제약 C&W + irse2(이중 전처리) + EOT.   [attack_cw_vaesel.py = attack_cw_nomask.py + --vae 선택(qwen|flux2) 만 추가, 2026-11-15]
  [attack_cw_decoy.py = attack_cw_vaesel.py + --decoy_img 만 추가, 2026-11-15]
  --decoy_img P : 신원 항을 무목표(소스에서 멀어지기)에서 표적(디코이 인물에게 가까워지기)으로 바꾼다.
                  각 인코더의 기준 임베딩을 소스 대신 디코이 이미지(자기 랜드마크로 정렬)로 두고 코사인 부호를 뒤집는다:
                  s_id = max_k(−cos_k(x, 디코이)) = −min_k cos_k(x, 디코이).  τ_id = −0.5 는 "모든 인코더에서 디코이와 cos ≥ 0.5".
                  json 의 s_id 는 음수(= −최소 디코이 cos). 없으면 원본과 동일 동작.
  --vae flux2 : VAE 항을 FLUX.2 VAE(black-forest-labs/FLUX.2-klein-9B/vae, AutoencoderKLFlux2 32ch, klein 4B·9B 공통)로 계산.
                잠재 정의는 qwen 과 같은 규약(encoder posterior mode, 파이프라인 BN 정규화·patchify 전). 기본 qwen = 원본과 동일 동작.

attack_eot_pilot.py 의 예산형(L∞ ≤ eps) 과 달리 L∞ 상한이 없다. 원조 C&W 처럼
왜곡을 목적함수에 넣고 c 로 제약과 저울질한다. eps 는 초기화 섭동 크기로만 쓴다.

  목적:  min_x  ‖x - x0‖²  s.t.  s_vae ≤ tau_vae,  s_id ≤ tau_id
  구현:  loss = ‖(x - x0) ⊙ wmap‖²  +  c · (w_vae · h_vae  +  w_id · h_id)
         h_vae = max(s_vae - tau_vae, 0)
         h_id  = max(s_id  - tau_id,  0)

  재파라미터화:  x = 0.5·(tanh(w) + 1)   -> [0,1] 전 범위. 상자 제약만 있고 L∞ 상한 없음
  c 이진탐색  :  --bsearch N. 제약을 만족시키는 가장 작은 c 를 찾는다(원조 C&W).
                 상한 미정이면 ×10 상향, 잡히면 이분법. best 는 라운드를 가로질러 유지.
  최선해 선택 :  위반이 작은 쪽 우선, 위반이 같으면(특히 0) 왜곡이 작은 쪽.

  s_id = max(s_irse_imn, s_irse_ss, s_r50[, s_g360])  ... 각 항은 EOT 뷰 K개 평균
         --r50_only 면 s_r50 단독, --irse_only 면 s_irse_imn 단독

  irse2 : 같은 IRSE-101 가중치(md5 b336459a)를 두 전처리로 통과시켜 별개 항으로 쓴다.
          - ImageNet 정규화 -> 112 nearest   (FaceShield / DiffFace 규약)
          - 전체이미지 [-1,1] -> 112 nearest (SimSwap 규약)
  EOT   : 매 스텝 랜덤 리사이즈 왕복(저주파) 뷰 K개를 만들어 ID 유사도를 평균한다.
          고주파에만 기대는 해를 배제해 전이성을 높인다 (k=4, min_scale=0.25).

주요 인자
  --tau_vae / --tau_id  제약 수준. 낮출수록 공격이 세고 왜곡이 커진다
  --w_vae / --w_id      항 배수(비율 축). 0 이면 그 항을 완전히 끈다
  --bsearch / --c_init  c 이진탐색 라운드 수와 시작값
  --c_vae / --c_id      bsearch=0 일 때 쓰는 고정 c
  --tex_mask            질감 마스킹 강도. >0 이면 평탄한 영역의 섭동에 더 큰 벌점
  --seed                초기화·EOT 난수 고정. c 격자처럼 미세한 비교에 필요
  --eps                 초기화 섭동 크기 (/255). L∞ 상한이 아니다
  --eot_k / --eot_min   EOT 뷰 수와 최소 스케일
  --shard / --num_shards  GPU 분할

앙상블 대상
  - Qwen-Image-Edit-2511 VAE (얼굴 영역 잠재 코사인)
  - ArcFace IRSE-101 (전처리 2종) + WebFace600K IR-50 (w600k_r50)
  - 선택: glint360k_r100 (--g360)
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
    parser.add_argument("--w_vae", type=float, default=1.0,
                        help="VAE 항 배수. 0 이면 항을 완전히 끈다")
    parser.add_argument("--w_id", type=float, default=1.0,
                        help="ID 항 배수. 0 이면 항을 완전히 끈다")
    parser.add_argument("--no_face_mask", action="store_true",
                        help="VAE 항을 얼굴 마스크가 아니라 잠재 전체에 건다 "
                             "(2026-07 cw_vae_direct.py 설정 재현). 이때 tau_vae 는 "
                             "전체 잠재 cos 이므로 얼굴영역 tau_vae 와 비교 금지.")
    parser.add_argument("--decoy_img", type=str, default=None,
                        help="표적 신원(디코이) 이미지. 주면 신원 항이 디코이와의 cos 를 올리는 표적 항이 된다(--tau_id 는 음수로: −목표 cos)")
    parser.add_argument("--vae", choices=["qwen", "flux2"], default="qwen",
                        help="VAE 항의 인코더. qwen = Qwen-Image-Edit-2511 VAE(기본, 원본과 동일), "
                             "flux2 = FLUX.2 VAE(klein 4B/9B 공통). tau_vae 는 인코더마다 다른 공간이라 직접 비교 금지.")
    parser.add_argument("--tex_mask", type=float, default=0.0,
                        help="질감 마스킹 강도. >0 이면 평탄한 영역의 섭동에 더 큰 벌점을\n                             준다. 값은 분모의 안정화 상수(작을수록 공격적). 0 이면 끔")
    parser.add_argument("--es_patience", type=int, default=0,
                        help="조기 종료: 최근 N 라운드 동안 최선 L2 개선이 --es_tol 미만이면 중단. 0=끔")
    parser.add_argument("--es_tol", type=float, default=0.005,
                        help="조기 종료 판정의 상대 개선 임계 (기본 0.5%)")
    parser.add_argument("--log_steps", type=int, default=0,
                        help=">0 이면 N 스텝마다 러닝 최선값을 [STEP] 으로 출력 (steps 곡선용)")
    parser.add_argument("--seed", type=int, default=None,
                        help="난수 시드. 지정하면 라운드마다 seed+rnd 로 고정해 초기화와 EOT 뷰\n                             난수를 제거한다. c 격자처럼 조건 간 차이가 작은 비교에 필요하다.\n                             기본값 None 이면 종전과 같이 시드를 건드리지 않는다")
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
    if args.vae == "flux2":
        from diffusers import AutoencoderKLFlux2
        print(f"[GPU {args.gpu}] Loading FLUX.2 VAE...", flush=True)
        vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-9B", subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    else:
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
        if args.vae == "flux2":                 # 2D VAE: [B,C,h,w] -> [B,C,1,h,w] 로 맞춰 아래 [:, :, 0] 인덱싱을 그대로 쓴다
            return vae.encode(t * 2.0 - 1.0).latent_dist.mode().unsqueeze(2)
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
        if args.no_face_mask:
            # 잠재 전체 (마스크 없음). VAE 항의 cos 가 전체 잠재 기준이 된다.
            m_face = torch.ones((Lh, Lw), dtype=torch.bool, device=dev)
        else:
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
            SG = 1.0
            if args.decoy_img:                                  # 표적(디코이) 모드: 기준 임베딩을 디코이로, 부호 반전
                _di = Image.open(args.decoy_img).convert("RGB").resize((W, H), Image.LANCZOS)
                _db = cv2.cvtColor(np.asarray(_di), cv2.COLOR_RGB2BGR)
                kps_d, _ = get_face_landmarks(app, _db)
                theta_d = r50._theta(kps_d, W, H)
                xd = torch.from_numpy(np.array(_di, dtype="float32") / 255.0).permute(2, 0, 1)[None].to(dev)
                _src = (e0_irse, e0_irse_ss, e0_r50)
                e0_irse = irse_embed(xd).detach()
                e0_irse_ss = irse_embed_ss(xd).detach()
                e0_r50 = r50.embed(xd * 255.0, kps_d, theta_d).detach()
                e0_g360 = g360_embed(xd, kps_d, theta_d).detach() if g360 is not None else None
                _sd = [float(F.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).mean())
                       for a, b in zip(_src, (e0_irse, e0_irse_ss, e0_r50))]
                print(f"[decoy] {args.decoy_img}: cos(소스, 디코이) irse {_sd[0]:.3f} irse_ss {_sd[1]:.3f} r50 {_sd[2]:.3f}", flush=True)
                SG = -1.0

        # 질감 마스킹 가중치: 사람 눈은 평탄한 면(뺨·배경) 위의 섭동을 머리카락이나
        # 윤곽 위의 것보다 훨씬 잘 알아챈다. 국소 표준편차의 역수를 가중치로 써서
        # 평탄한 영역의 섭동에 더 큰 비용을 매긴다.
        if args.tex_mask > 0:
            _g = x0.mean(1, keepdim=True)
            _k = 9
            _mu = F.avg_pool2d(_g, _k, 1, _k // 2)
            _s2 = (F.avg_pool2d(_g * _g, _k, 1, _k // 2) - _mu * _mu).clamp(min=0)
            wmap = 1.0 / (_s2.sqrt() + args.tex_mask)
            wmap = (wmap / wmap.mean()).detach()
        else:
            wmap = None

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
        best_hist = []          # 라운드별 러닝 최선 L2 (조기 종료 판정용)
        stopped_at = None

        for rnd in range(n_round):
            # 시드 고정 시 초기화와 EOT 뷰 난수를 재현 가능하게 만든다. 이미지별로
            # 다른 실현을 쓰되(1000*idx), 같은 (이미지, 라운드) 는 c 와 무관하게
            # 같은 난수를 받으므로 격자 칸 사이의 차이가 오직 c 에서만 온다.
            if args.seed is not None:
                _s = args.seed + 1000 * idx + rnd
                random.seed(_s)
                np.random.seed(_s % (2 ** 32))
                torch.manual_seed(_s)
                torch.cuda.manual_seed_all(_s)
            # 원조 C&W 재파라미터화: x_adv = 0.5(tanh(w)+1). [0,1] 전 범위를 덮으므로
            # L∞ 상한이 없다. eps 는 초기화 섭동 크기로만 쓴다.
            _x = (x0 + torch.empty_like(x0).uniform_(-args.eps/255.0, args.eps/255.0)).clamp(1e-6, 1-1e-6)
            w = torch.atanh(2 * _x - 1).clone().requires_grad_(True)
            opt = torch.optim.Adam([w], lr=args.lr)
            round_feasible = False
            sbar = tqdm(range(args.steps), desc=f"  {sid} r{rnd} c={c_cur:.0f}", unit="step",
                        leave=False, dynamic_ncols=True, mininterval=1.0)
            for step in sbar:
                opt.zero_grad(set_to_none=True)
                x_adv = 0.5 * (torch.tanh(w) + 1.0)
                delta = x_adv - x0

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
                s_i = SG * sum(F.cosine_similarity(irse_embed(v).float(),
                                              e0_irse.float()).mean() for v in views) / kv
                # [절제 2026-09-19] --irse_only : r50 은 기록용으로만 계산(기울기 없음)
                with torch.set_grad_enabled(not args.irse_only):
                    s_r = SG * sum(F.cosine_similarity(r50.embed(v * 255.0, kps, theta).float().flatten(1),
                                                  e0_r50.float().flatten(1)).mean() for v in views) / kv
                # [절제 2026-09-18] --r50_only : 신원 항을 r50 단독으로
                if args.irse_only:
                    s_id = s_i
                else:
                    s_id = s_r if args.r50_only else torch.maximum(s_i, s_r)
                if (not args.r50_only) and (not args.irse_only) and (not args.no_irse2):
                    s_n = SG * sum(F.cosine_similarity(irse_embed_ss(v).float(),
                                                  e0_irse_ss.float()).mean() for v in views) / kv
                    s_id = torch.maximum(s_id, s_n)
                else:
                    s_n = torch.zeros((), device=dev)
                if g360 is not None and not args.r50_only and not args.irse_only:
                    s_g = SG * sum(F.cosine_similarity(g360_embed(v, kps, theta).float(),
                                                  e0_g360.float()).mean() for v in views) / kv
                    s_id = torch.maximum(s_id, s_g)
                else:
                    s_g = torch.zeros((), device=dev)

                _d = delta if wmap is None else delta * wmap
                cost = (_d * _d).sum()                # 원조 C&W 는 제곱 L2 를 쓴다
                # [2026-10-15] kappa 제거. clamp(.., min=-k) 와 max(.., 0) 은 기울기가
                # 동일하고(상수 오프셋 차이뿐) k 는 사실상 tau 의 재표기였다. 게다가
                # 달성 판정은 tau 로 하면서 기울기는 tau-k 까지 밀어 둘이 어긋났다.
                h_vae = torch.clamp(s_v - args.tau_vae, min=0.0)
                h_id = torch.clamp(s_id - args.tau_id, min=0.0)
                # c_cur 는 크기 축(이진탐색), w_* 는 비율 축. 0 이면 그 항이 완전히 꺼진다.
                loss = cost + c_cur * args.w_vae * h_vae + c_cur * args.w_id * h_id

                loss.backward()
                opt.step()

                # Track best iterate
                _vv = float(s_v.item() - args.tau_vae) if args.w_vae > 0 else 0.0
                _vi = float(s_id.item() - args.tau_id) if args.w_id > 0 else 0.0
                cur_viol = max(_vv, _vi, 0.0)
                cur_cost = float(cost.item())
                if cur_viol <= 1e-6:
                    round_feasible = True
                if args.log_steps and (step % args.log_steps == 0 or step == args.steps - 1):
                    print(f"[STEP] sid={sid} rnd={rnd} step={step} "
                          f"best_viol={best_viol:.6f} "
                          f"best_L2={best_stats.get('L2', float('nan')):.4f}", flush=True)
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
                        "L2": float(delta.flatten().norm(p=2).item()),
                        "L2sq": cur_cost,
                        "Linf": float(delta.abs().max().item() * 255),
                        "c": c_cur,
                        "w_vae": args.w_vae,
                        "w_id": args.w_id,
                        "round": rnd
                    }

            c_hist.append((round(c_cur, 2), round_feasible))
            # 라운드별 러닝 최선값. 최선해는 전 라운드에 걸쳐 유지되므로
            # 이 수열이 곧 bsearch=1..N 각각의 결과와 같다(중첩 비교).
            print(f"[ROUND] sid={sid} rnd={rnd} c={c_cur:.4f} feas={int(round_feasible)} "
                  f"best_viol={best_viol:.6f} best_L2={best_stats.get('L2', float('nan')):.4f} "
                  f"best_Linf={best_stats.get('Linf', float('nan')):.1f} "
                  f"best_round={best_stats.get('round', -1)}", flush=True)

            # 조기 종료: 최선해는 전 라운드에 걸쳐 유지되므로 러닝 최선 L2 는 단조
            # 비증가다. 최근 patience 라운드 동안 상대 개선이 es_tol 미만이면
            # 더 돌려도 얻을 게 없다고 보고 중단한다. tau 가 깊으면 알아서 더 돈다.
            best_hist.append(best_stats.get("L2", float("inf")))
            if args.es_patience and len(best_hist) > args.es_patience and best_viol <= 1e-6:
                ref = best_hist[-(args.es_patience + 1)]
                cur = best_hist[-1]
                if ref < float("inf") and (ref - cur) <= args.es_tol * abs(ref):
                    stopped_at = rnd + 1
                    print(f"[EARLYSTOP] sid={sid} rnd={rnd} "
                          f"L2 {ref:.4f}->{cur:.4f} (개선 {100*(ref-cur)/max(ref,1e-9):.3f}% "
                          f"< {100*args.es_tol:.1f}%) — {rnd+1}/{n_round} 라운드에서 중단", flush=True)
                    break

            if args.bsearch:
                # 무제약 체제에서는 c 를 키우면 어떤 tau 에도 도달할 수 있으므로
                # 상한이 미정일 때 상향(x10) 탐색을 한다. 상한이 잡히면 통상적인
                # 이분법으로 수축하며, best-iterate 추적이 전 라운드의 최선해를 남긴다.
                if round_feasible:          # 성공 -> c 를 낮춰 더 작은 delta 를 노린다
                    c_hi = min(c_hi, c_cur); c_cur = (c_lo + c_hi) / 2
                else:                       # 실패 -> 하한을 올리되 c_init 위로는 가지 않는다
                    c_lo = max(c_lo, c_cur)
                    c_cur = (c_lo + c_hi) / 2 if c_hi < float("inf") else c_cur * 10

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
            "H": H,
            "seed": args.seed,
            "es_patience": args.es_patience,
            "rounds_run": stopped_at if stopped_at else n_round,
            "best_hist": [round(x, 4) for x in best_hist if x != float("inf")],
            "tex_mask": args.tex_mask,
            "tau_vae": args.tau_vae,
            "tau_id": args.tau_id,
            "steps": args.steps,
            "c_hist": c_hist,
            # 실행 인자 전체. 파일럿 점검이 config 와 대조하는 데 쓴다.
            "args": {k: v for k, v in vars(args).items()
                     if isinstance(v, (int, float, str, bool, type(None)))},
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
