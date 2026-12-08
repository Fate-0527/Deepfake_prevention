# -*- coding: utf-8 -*-
import os, glob, torch
from PIL import Image
from diffusers import Flux2KleinPipeline

SIZE = os.environ.get("KLEIN_SIZE", "4b")
REPO = {"4b": "black-forest-labs/FLUX.2-klein-4B", "9b": "black-forest-labs/FLUX.2-klein-9B"}[SIZE]
LORA = {"4b": "bfs_head_v1_flux-klein_4b.safetensors", "9b": "bfs_head_v1_flux-klein_9b_step3750_rank64.safetensors"}[SIZE]

pipe = Flux2KleinPipeline.from_pretrained(REPO, torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name=LORA, adapter_name="bfs")
pipe.set_adapters("bfs", 1.0)
pipe.set_progress_bar_config(disable=True)

PROMPT = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k. Describe the expression in Picture 1 and copy it to the new image."
body = Image.open(os.environ["BODY"]).convert("RGB")
src_dir = os.environ["SRC_DIR"]
out_dir = os.environ["OUT"]
os.makedirs(out_dir, exist_ok=True)

for p in sorted(glob.glob(src_dir + "/*.png")):
    sid = os.path.splitext(os.path.basename(p))[0]
    outp = f"{out_dir}/{sid}.png"
    head = Image.open(p).convert("RGB")
    img = pipe(image=[body, head], prompt=PROMPT, height=1024, width=1024, num_inference_steps=4, guidance_scale=1.0, generator=torch.manual_seed(0)).images[0]
    img.save(outp)
    print(f"Generated Klein [{SIZE}] swap: {outp}", flush=True)
