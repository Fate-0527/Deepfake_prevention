# -*- coding: utf-8 -*-
"""Swap every protected_kappasweep/*.png that doesn't have a swap yet.
Run: CUDA_VISIBLE_DEVICES=0 python celeba_study/swap_kappa_sweep.py
"""
import os, glob, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

HERE=os.path.dirname(os.path.abspath(__file__))
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
IN_DIR=os.path.join(HERE,"protected_kappasweep"); OUT_DIR=os.path.join(HERE,"swaps_kappasweep")
os.makedirs(OUT_DIR,exist_ok=True)
SHARD=int(os.environ.get("SHARD","0")); NSHARDS=int(os.environ.get("NSHARDS","1"))
PROMPT=("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
        "and black dress. Keep image 1's background, lighting, and camera framing. "
        "One coherent photorealistic person.")

todo=[]
for idx,p in enumerate(sorted(glob.glob(os.path.join(IN_DIR,"*.png")))):
    if idx%NSHARDS!=SHARD: continue
    tag=os.path.basename(p)[:-4]
    out=os.path.join(OUT_DIR,f"{tag}.png")
    if not os.path.exists(out): todo.append((tag,p,out))
print(f"shard {SHARD}/{NSHARDS}: {len(todo)} to swap", flush=True)
if not todo: raise SystemExit(0)

pipe=QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs",1.0)
body=Image.open(ROOT+"data/target.jpg").convert("RGB")
print("pipeline loaded", flush=True)

for i,(tag,p,out) in enumerate(todo,1):
    try:
        head=Image.open(p).convert("RGB")
        img=pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
                 generator=torch.manual_seed(0), true_cfg_scale=4.0,
                 num_inference_steps=20, num_images_per_prompt=1).images[0]
        img.save(out); print(f"[{i}/{len(todo)}] saved {tag}", flush=True)
    except Exception as e:
        print(f"[{i}/{len(todo)}] FAILED {tag}: {repr(e)[:120]}", flush=True)
print("SWAP KAPPA SWEEP DONE", flush=True)
