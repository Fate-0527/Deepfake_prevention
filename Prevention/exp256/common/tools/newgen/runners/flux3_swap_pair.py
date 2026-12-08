# -*- coding: utf-8 -*-
"""FLUX 3 Image Klein 헤드스왑 페어 러너 (diffusers 0.43.0, 모듈형 전용).

FLUX 3 는 일반 파이프라인 클래스가 없다. 모듈형 파이프라인으로만 실행한다.

env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]
     [FLUX3_VARIANT] distilled(기본) | base
     [FLUX3_STEPS]   기본: distilled 16 / base 28
     [FLUX3_SIZE]    출력 변, 기본 1024

주의: BFS head-swap LoRA 가 없다. 프롬프트만으로 하는 제로샷 헤드스왑이다.
      gated 저장소라 HF 계정에서 라이선스 동의가 선행돼야 로드된다.
"""
import os, sys, torch
from PIL import Image

sys.path.insert(0, '/data2/deepfake/exp256/tools/remote_swap')   # pairs_util 단일 출처
from pairs_util import load_pairs, out_path

VARIANT = os.environ.get('FLUX3_VARIANT', 'distilled')
SIZE    = int(os.environ.get('FLUX3_SIZE', '1024'))
REPO    = {'distilled': 'black-forest-labs/flux-3-image-klein',
           'base':      'black-forest-labs/flux-3-image-klein-base'}[VARIANT]
STEPS   = int(os.environ.get('FLUX3_STEPS', '16' if VARIANT == 'distilled' else '28'))

if VARIANT == 'distilled':
    from diffusers.modular_pipelines import Flux3DistilledModularPipeline as PipeCls
else:
    from diffusers.modular_pipelines import Flux3ModularPipeline as PipeCls

PROMPT = ("head_swap: start with Picture 1 as the base image, keeping its lighting, environment, "
          "and background. remove the head from Picture 1 completely and replace it with the head "
          "from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. "
          "copy the direction of the eye, head rotation, micro expressions from Picture 1, high "
          "quality, sharp details, 4k. Describe the expression in Picture 1 and copy it to the new image.")

pipe = PipeCls.from_pretrained(REPO)
pipe.load_components(torch_dtype=torch.bfloat16)
pipe.to('cuda')
print(f'[flux3] variant={VARIANT} repo={REPO} steps={STEPS} size={SIZE}', flush=True)

n = 0
for pid, src, tgt in load_pairs():
    outp = out_path(pid)
    if os.path.exists(outp):
        continue
    body = Image.open(tgt).convert('RGB')   # Picture 1 = 몸/배경
    head = Image.open(src).convert('RGB')   # Picture 2 = 신원 제공(보호 대상)
    imgs = pipe(prompt=PROMPT, image=[body, head],
                height=SIZE, width=SIZE,
                num_inference_steps=STEPS,
                generator=torch.manual_seed(0),
                output_type='pil', output='images')
    img = imgs[0] if isinstance(imgs, (list, tuple)) else imgs
    img.save(outp); n += 1
    if n % 20 == 0:
        print('F3', n, flush=True)
print(f'FLUX3_PAIR_DONE {VARIANT} {n}', flush=True)
