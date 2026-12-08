import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # -> qwen_edit_attack
# -*- coding: utf-8 -*-
"""Batch headswap for the eps-sweep: load the Qwen pipeline ONCE, run the real
headswap on each protected_eps*.png, save results to target_preserve/outputs/attack_eps{NNN}.png.
Run: CUDA_VISIBLE_DEVICES=0 python target_preserve/sweep_swap.py
"""
import os, glob, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

HERE=os.path.join(os.getcwd(),"target_preserve")
PROTD=os.path.join(HERE,"protected"); OUTD=os.path.join(HERE,"outputs")
BASE="Qwen/Qwen-Image-Edit-2511"
PROMPT=("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
        "and black dress. Keep image 1's background, lighting, and camera framing. "
        "One coherent photorealistic person.")

pipe=QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs", 1.0)
body=Image.open("data/target.jpg").convert("RGB")
print("pipeline loaded", flush=True)

def swap(head_path, out_path):
    head=Image.open(head_path).convert("RGB")
    out=pipe(image=[body, head], prompt=PROMPT, negative_prompt=" ",
             generator=torch.manual_seed(0), true_cfg_scale=4.0,
             num_inference_steps=40, num_images_per_prompt=1).images[0]
    out.save(out_path); print(f"saved {os.path.basename(out_path)}", flush=True)

for p in sorted(glob.glob(os.path.join(PROTD,"protected_eps*.png"))):
    tag=os.path.basename(p).replace("protected_","").replace(".png","")   # eps016
    swap(p, os.path.join(OUTD, f"attack_{tag}.png"))
print("SWAP SWEEP DONE", flush=True)
