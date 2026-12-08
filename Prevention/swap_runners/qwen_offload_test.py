# -*- coding: utf-8 -*-
"""Qwen-Image-Edit + BFS LoRA 페어 러너. env: PAIRS_CSV, OUT, QWEN_MODEL, BFS_LORA, [SRC_OVERRIDE_DIR]"""
import os, sys, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pairs_util import load_pairs, out_path
from diffusers import QwenImageEditPlusPipeline
MODEL = os.environ.get('QWEN_MODEL', 'Qwen/Qwen-Image-Edit-2511')
LORA = os.environ.get('BFS_LORA', 'bfs_head_v5_2511_original.safetensors')
PROMPT = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."
import time
_t0=time.time()
pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
if os.environ.get('QWEN_OFFLOAD','0')=='1':
    pipe.enable_model_cpu_offload()      # 활성 서브모듈만 GPU 상주 → 48GB 에 적재
    print(f'[qwen] cpu-offload 모드, 로드 {time.time()-_t0:.0f}s', flush=True)
else:
    pipe = pipe.to('cuda')
    print(f'[qwen] full-cuda 모드, 로드 {time.time()-_t0:.0f}s', flush=True)
pipe.load_lora_weights('Alissonerdx/BFS-Best-Face-Swap', weight_name=LORA, adapter_name='bfs')
pipe.set_adapters('bfs', 1.0); pipe.set_progress_bar_config(disable=True)
n = 0
for pid, src, tgt in load_pairs():
    outp = out_path(pid)
    if os.path.exists(outp): continue
    _t1=time.time()
    body = Image.open(tgt).convert('RGB'); head = Image.open(src).convert('RGB')
    img = pipe(image=[body, head], prompt=PROMPT, negative_prompt=' ',
               generator=torch.manual_seed(0), true_cfg_scale=4.0, num_inference_steps=20).images[0]
    img.save(outp); n += 1
    print(f'QW {n} {time.time()-_t1:.1f}s  peak={torch.cuda.max_memory_allocated()/2**30:.1f}GB', flush=True)
print(f'QWEN_PAIR_DONE {n}', flush=True)
