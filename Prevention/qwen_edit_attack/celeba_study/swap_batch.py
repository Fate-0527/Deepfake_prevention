# -*- coding: utf-8 -*-
"""Batch headswap for the FFHQ study: load the Qwen pipeline ONCE, swap every protected
image in this GPU's shard that has no swap yet. Resumable (skips existing outputs).
Run: CUDA_VISIBLE_DEVICES=0 SHARD=0 NSHARDS=2 python celeba_study/swap_batch.py
"""
import os, glob, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

HERE=os.path.dirname(os.path.abspath(__file__))
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
SHARD=int(os.environ.get("SHARD","0")); NSHARDS=int(os.environ.get("NSHARDS","2"))
METHOD=os.environ.get("METHOD","plain")
os.makedirs(os.path.join(HERE,"swaps"),exist_ok=True)
PROMPT=("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
        "and black dress. Keep image 1's background, lighting, and camera framing. "
        "One coherent photorealistic person.")

todo=[]
for p in sorted(glob.glob(os.path.join(HERE,"protected",f"*_{METHOD}.png"))):
    sid=os.path.basename(p).split("_")[0]
    if (int(sid)%NSHARDS)!=SHARD: continue
    out=os.path.join(HERE,"swaps",f"{sid}_{METHOD}.png")
    if os.path.exists(out): continue
    todo.append((sid,p,out))
print(f"shard {SHARD}/{NSHARDS} method={METHOD}: {len(todo)} to swap", flush=True)
if not todo: raise SystemExit(0)

pipe=QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs",1.0)
body=Image.open(ROOT+"data/target.jpg").convert("RGB")
print("pipeline loaded", flush=True)

for i,(sid,p,out) in enumerate(todo,1):
    try:
        head=Image.open(p).convert("RGB")
        img=pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
                 generator=torch.manual_seed(0), true_cfg_scale=4.0,
                 num_inference_steps=20, num_images_per_prompt=1).images[0]
        img.save(out); print(f"[{i}/{len(todo)}] saved {os.path.basename(out)}", flush=True)
    except Exception as e:
        print(f"[{i}/{len(todo)}] FAILED {sid}: {repr(e)[:120]}", flush=True)
print("SWAP SHARD DONE", flush=True)
