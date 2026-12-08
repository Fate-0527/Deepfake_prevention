# -*- coding: utf-8 -*-
"""Swap the UNPROTECTED (clean) FFHQ sources for a few chosen IDs, so we can compare
clean-swap vs protected-swap side by side. Same pipeline/steps as swap_batch.py (20 steps).
Run: CUDA_VISIBLE_DEVICES=0 python celeba_study/swap_clean_compare.py
"""
import os, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

HERE=os.path.dirname(os.path.abspath(__file__))
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
IDS=os.environ.get("IDS","00017,00097,00196").split(",")
OUT=os.path.join(HERE,"swaps_clean"); os.makedirs(OUT,exist_ok=True)
PROMPT=("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
        "and black dress. Keep image 1's background, lighting, and camera framing. "
        "One coherent photorealistic person.")

pipe=QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs",1.0)
body=Image.open(ROOT+"data/target.jpg").convert("RGB")
print("pipeline loaded", flush=True)

for sid in IDS:
    out=os.path.join(OUT,f"{sid}_clean.png")
    if os.path.exists(out): print(f"skip {sid}", flush=True); continue
    head=Image.open(os.path.join(HERE,"sources_ffhq",f"{sid}.png")).convert("RGB")
    img=pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
             generator=torch.manual_seed(0), true_cfg_scale=4.0,
             num_inference_steps=20, num_images_per_prompt=1).images[0]
    img.save(out); print(f"saved {out}", flush=True)
print("DONE", flush=True)
