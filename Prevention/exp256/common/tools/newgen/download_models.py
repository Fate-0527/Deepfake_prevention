# -*- coding: utf-8 -*-
"""최신 생성 모델 가중치 내려받기 (exp256/tools/newgen).

사용: venv_qwen21_flux3/bin/python download_models.py [repo_key ...]
인자 없으면 접근 가능한 전부.

주의: flux-3-image-klein / -base 는 gated 라 HF 계정에서 라이선스 동의가 먼저 필요하다.
      동의 후 이 스크립트를 다시 돌리면 받아진다.
"""
import sys, time
from huggingface_hub import snapshot_download

# 원본 BFL 체크포인트(model.safetensors/ae.safetensors)와 양자화 변형은 받지 않는다.
# diffusers 모듈형 파이프라인은 transformer/ text_encoder/ vae/ + modular_model_index.json 만 쓴다.
KLEIN_IGNORE = ["model.safetensors", "ae.safetensors", "variants/*",
                "*.jpg", "*.jpeg", "*.png", "assets/*"]
IMG_IGNORE = ["*.jpg", "*.jpeg", "*.png", "assets/*"]

REPOS = {
    "qwen21":        dict(repo_id="Qwen/Qwen-Image-2.1",                    ignore_patterns=IMG_IGNORE),
    "qwen21turbo":   dict(repo_id="Qwen/Qwen-Image-2.1-Turbo",              ignore_patterns=IMG_IGNORE),
    "klein3pup":     dict(repo_id="black-forest-labs/flux-3-image-klein-pup", ignore_patterns=IMG_IGNORE),
    "klein3":        dict(repo_id="black-forest-labs/flux-3-image-klein",     ignore_patterns=KLEIN_IGNORE),
    "klein3base":    dict(repo_id="black-forest-labs/flux-3-image-klein-base",ignore_patterns=KLEIN_IGNORE),
}

keys = sys.argv[1:] or list(REPOS)
ok, fail = [], []
for k in keys:
    if k not in REPOS:
        print(f"[SKIP] 알 수 없는 키: {k}", flush=True); continue
    cfg = REPOS[k]
    print(f"\n=== {k}  ({cfg['repo_id']}) ===", flush=True)
    t0 = time.time()
    try:
        p = snapshot_download(max_workers=8, **cfg)
        print(f"[OK] {k}  {time.time()-t0:.0f}s  -> {p}", flush=True)
        ok.append(k)
    except Exception as e:
        print(f"[FAIL] {k}  {type(e).__name__}: {str(e)[:200]}", flush=True)
        fail.append(k)

print(f"\n성공 {len(ok)}: {ok}\n실패 {len(fail)}: {fail}", flush=True)
