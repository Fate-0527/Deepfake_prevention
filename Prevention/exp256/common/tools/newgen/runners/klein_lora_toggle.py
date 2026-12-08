# -*- coding: utf-8 -*-
"""FLUX.2 Klein 페어 러너 + LoRA 토글 (remote_swap 정본의 변형, 정본은 수정하지 않음).

env 추가: USE_LORA=1(기본, 정본과 동일) | 0(LoRA 미적용)
          LORA_SCALE=1.0 (세기)
"""
import os, sys, torch
from PIL import Image
sys.path.insert(0, '/data2/deepfake/exp256/tools/remote_swap')
from pairs_util import load_pairs, out_path
from diffusers import Flux2KleinPipeline
SIZE = os.environ.get('KLEIN_SIZE', '4b')
REPO = {'4b': 'black-forest-labs/FLUX.2-klein-4B', '9b': 'black-forest-labs/FLUX.2-klein-9B'}[SIZE]
LORA = {'4b': 'bfs_head_v1_flux-klein_4b.safetensors', '9b': 'bfs_head_v1_flux-klein_9b_step3750_rank64.safetensors'}[SIZE]
PROMPT = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k. Describe the expression in Picture 1 and copy it to the new image."
pipe = Flux2KleinPipeline.from_pretrained(REPO, torch_dtype=torch.bfloat16).to('cuda')
USE_LORA = os.environ.get('USE_LORA', '1') != '0'
SCALE = float(os.environ.get('LORA_SCALE', '1.0'))
if USE_LORA:
    pipe.load_lora_weights('Alissonerdx/BFS-Best-Face-Swap', weight_name=LORA, adapter_name='bfs')
    pipe.set_adapters('bfs', SCALE)          # <- LoRA 세기. 이게 LoRA 제어다
pipe.set_progress_bar_config(disable=True)    # <- 진행바. LoRA 와 무관
print(f'[klein] variant={SIZE} lora={"on scale=%g" % SCALE if USE_LORA else "OFF"}', flush=True)
n = 0
for pid, src, tgt in load_pairs():
    outp = out_path(pid)
    if os.path.exists(outp): continue
    body = Image.open(tgt).convert('RGB'); head = Image.open(src).convert('RGB')
    img = pipe(image=[body, head], prompt=PROMPT, height=1024, width=1024,
               num_inference_steps=4, guidance_scale=1.0, generator=torch.manual_seed(0)).images[0]
    img.save(outp); n += 1
    if n % 20 == 0: print('KL', n, flush=True)
print(f'KLEIN_PAIR_DONE {SIZE} {n}', flush=True)
