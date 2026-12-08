# -*- coding: utf-8 -*-
"""Decide the cheapest swap step count that still gives the SAME protection verdict.
Runs the real headswap at several num_inference_steps on both a CLEAN source (must stay
identifiable) and a PROTECTED source (must stay protected), so we can check the ISM
decision boundary (0.30) is unchanged, not just that ISM is 'close'.
Run: CUDA_VISIBLE_DEVICES=1 python celeba_study/step_ablation.py
"""
import os, time, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

HERE=os.path.dirname(os.path.abspath(__file__))
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
OUT=os.path.join(HERE,"results","steps"); os.makedirs(OUT,exist_ok=True)
STEPS=[int(s) for s in os.environ.get("STEPS_LIST","40,28,20,14,10").split(",")]
PROMPT=("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
        "and black dress. Keep image 1's background, lighting, and camera framing. "
        "One coherent photorealistic person.")
CASES=[("clean",   ROOT+"data/source.webp"),
       ("protected",os.path.join(ROOT,"target_preserve","protected","protect_cw_tau-0.30_arcface.png"))]

pipe=QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs",1.0)
body=Image.open(ROOT+"data/target.jpg").convert("RGB")
print("pipeline loaded", flush=True)

for tag,path in CASES:
    head=Image.open(path).convert("RGB")
    for n in STEPS:
        out=os.path.join(OUT,f"{tag}_s{n:02d}.png")
        if os.path.exists(out): print(f"skip {tag} s={n}", flush=True); continue
        t0=time.time()
        img=pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
                 generator=torch.manual_seed(0), true_cfg_scale=4.0,
                 num_inference_steps=n, num_images_per_prompt=1).images[0]
        img.save(out)
        print(f"{tag:10s} steps={n:3d}  {time.time()-t0:6.1f}s  -> {os.path.basename(out)}", flush=True)
print("STEP ABLATION DONE", flush=True)
