





# -*- coding: utf-8 -*-
"""Qwen-Image 2.1 헤드스왑 페어 러너 (diffusers 0.43.0, 일반 파이프라인).

env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]
     [QWEN21_MODEL]  기본 Qwen/Qwen-Image-2.1  (터보는 Qwen/Qwen-Image-2.1-Turbo)
     [QWEN21_STEPS]  미지정 시 파이프라인 기본 스케줄 사용
     [QWEN21_CFG]    기본 1.0 (2.1 은 무가이던스 샘플링이 기본)
     [QWEN21_RES]    output_resolution, 기본 1024

주의: 이 모델에는 BFS head-swap LoRA 가 없다. 프롬프트만으로 하는 제로샷 헤드스왑이라
      LoRA 를 쓴 qwen2509/2511/klein 계열과 직접 비교할 때 이 차이를 반드시 병기할 것.
"""
import os, sys, torch
from PIL import Image

sys.path.insert(0, '/data2/deepfake/exp256/tools/remote_swap')   # pairs_util 단일 출처
from pairs_util import load_pairs, out_path
from diffusers import QwenImage21Pipeline

MODEL = os.environ.get('QWEN21_MODEL', 'Qwen/Qwen-Image-2.1')
RES   = int(os.environ.get('QWEN21_RES', '1024'))
CFG   = float(os.environ.get('QWEN21_CFG', '1.0'))
STEPS = os.environ.get('QWEN21_STEPS')

# 기존 러너(qwen_batch_lora_pair.py / klein_swap_pair.py)와 글자 그대로 동일한 프롬프트
PROMPT = ("head_swap: start with Picture 1 as the base image, keeping its lighting, environment, "
          "and background. remove the head from Picture 1 completely and replace it with the head "
          "from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. "
          "copy the direction of the eye, head rotation, micro expressions from Picture 1, high "
          "quality, sharp details, 4k. Describe the expression in Picture 1 and copy it to the new image.")

pipe = QwenImage21Pipeline.from_pretrained(MODEL, dtype=torch.bfloat16).to('cuda')
pipe.set_progress_bar_config(disable=True)
print(f'[qwen21] model={MODEL} res={RES} cfg={CFG} steps={STEPS or "pipeline default"}', flush=True)

kw = dict(output_resolution=RES, true_cfg_scale=CFG)
if CFG > 1.0:
    kw['negative_prompt'] = ' '
if STEPS:
    kw['num_inference_steps'] = int(STEPS)

n = 0
for pid, src, tgt in load_pairs():
    outp = out_path(pid)
    if os.path.exists(outp):
        continue
    body = Image.open(tgt).convert('RGB')   # Picture 1 = 몸/배경
    head = Image.open(src).convert('RGB')   # Picture 2 = 신원 제공(보호 대상)
    img = pipe(image=[body, head], prompt=PROMPT,
               generator=torch.manual_seed(0), **kw).images[0]
    img.save(outp); n += 1
    if n % 10 == 0:
        print('Q21', n, flush=True)
print(f'QWEN21_PAIR_DONE {n}', flush=True)
