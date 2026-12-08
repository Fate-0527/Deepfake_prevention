# -*- coding: utf-8 -*-
import torch, os, glob
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

m_name = os.environ.get("QWEN_MODEL", "Qwen/Qwen-Image-Edit-2509")
lora_file = "bfs_head_v5_2511_original.safetensors" if "2511" in m_name else "bfs_head_v5_original.safetensors"

pipe = QwenImageEditPlusPipeline.from_pretrained(m_name, torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name=lora_file, adapter_name="bfs")
pipe.set_adapters("bfs", 1.0)
pipe.set_progress_bar_config(disable=True)

PROMPT = "Replace the entire person in image 1 with the woman in image 2 - her face, hair, and black dress. Keep image 1's background, lighting, and camera framing. One coherent photorealistic person."
body = Image.open(os.environ["BODY"]).convert("RGB")
src_dir = os.environ["SRC_DIR"]
out_dir = os.environ["OUT"]
os.makedirs(out_dir, exist_ok=True)

for p in sorted(glob.glob(src_dir + "/*.png")):
    sid = os.path.splitext(os.path.basename(p))[0]
    outp = f"{out_dir}/{sid}.png"
    head = Image.open(p).convert("RGB")
    img = pipe(image=[body, head], prompt=PROMPT, negative_prompt=" ", generator=torch.manual_seed(0), true_cfg_scale=4.0, num_inference_steps=20).images[0]
    img.save(outp)
    print(f"Generated Qwen [{m_name}] swap: {outp}", flush=True)
