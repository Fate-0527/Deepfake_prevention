# -*- coding: utf-8 -*-
"""Qwen-Image-Edit + BFS head_swap LoRA 배치 러너 (driver_bench_vae.sh 규약 복원)
env: QWEN_MODEL, BFS_LORA, BFS_PROMPT, SRC_DIR, OUT, BODY
"""
import os, glob, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen-Image-Edit-2511")
LORA  = os.environ.get("BFS_LORA", "bfs_head_v5_2511_original.safetensors")
PROMPT = os.environ["BFS_PROMPT"]

pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name=LORA, adapter_name="bfs")
pipe.set_adapters("bfs", 1.0)
pipe.set_progress_bar_config(disable=True)

body = Image.open(os.environ["BODY"]).convert("RGB")
src_dir, out_dir = os.environ["SRC_DIR"], os.environ["OUT"]
os.makedirs(out_dir, exist_ok=True)

for p in sorted(glob.glob(src_dir + "/*.png")):
    sid = os.path.splitext(os.path.basename(p))[0]
    outp = f"{out_dir}/{sid}.png"
    if os.path.exists(outp):
        print("skip", sid, flush=True); continue
    head = Image.open(p).convert("RGB")
    img = pipe(image=[body, head], prompt=PROMPT, negative_prompt=" ",
               generator=torch.manual_seed(0), true_cfg_scale=4.0,
               num_inference_steps=20).images[0]
    img.save(outp)
    print("QW", sid, flush=True)
print("QWEN_BATCH_DONE", flush=True)
