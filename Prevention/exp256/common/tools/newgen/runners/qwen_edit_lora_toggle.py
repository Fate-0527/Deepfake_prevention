# -*- coding: utf-8 -*-
"""Qwen-Image-Edit 페어 러너 + LoRA 토글 (remote_swap 정본의 변형, 정본은 수정하지 않음).

env 추가: USE_LORA=1(기본, 정본과 동일) | 0(LoRA 미적용)
          LORA_SCALE=1.0 (세기)
"""
import os, sys, torch
from PIL import Image
sys.path.insert(0, '/data2/deepfake/exp256/tools/remote_swap')
from pairs_util import load_pairs, out_path
from diffusers import QwenImageEditPlusPipeline
MODEL = os.environ.get('QWEN_MODEL', 'Qwen/Qwen-Image-Edit-2511')
LORA = os.environ.get('BFS_LORA', 'bfs_head_v5_2511_original.safetensors')
PROMPT = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."
pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to('cuda')
USE_LORA = os.environ.get('USE_LORA', '1') != '0'
SCALE = float(os.environ.get('LORA_SCALE', '1.0'))
if USE_LORA:
    pipe.load_lora_weights('Alissonerdx/BFS-Best-Face-Swap', weight_name=LORA, adapter_name='bfs')
    pipe.set_adapters('bfs', SCALE)          # <- LoRA 세기. 이게 LoRA 제어다
else:
    pass                                      # 아예 load 하지 않는 것이 가장 깨끗한 no-LoRA
pipe.set_progress_bar_config(disable=True)    # <- 진행바. LoRA 와 무관
print(f'[qwen-edit] lora={"on scale=%g" % SCALE if USE_LORA else "OFF"} model={MODEL}', flush=True)
n = 0
for pid, src, tgt in load_pairs():
    outp = out_path(pid)
    if os.path.exists(outp): continue
    body = Image.open(tgt).convert('RGB'); head = Image.open(src).convert('RGB')
    img = pipe(image=[body, head], prompt=PROMPT, negative_prompt=' ',
               generator=torch.manual_seed(0), true_cfg_scale=4.0, num_inference_steps=20).images[0]
    img.save(outp); n += 1
    if n % 10 == 0: print('QW', n, flush=True)
print(f'QWEN_PAIR_DONE {n}', flush=True)
