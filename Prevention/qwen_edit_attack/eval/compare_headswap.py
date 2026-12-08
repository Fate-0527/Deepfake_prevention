import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""End-to-end: run the real Qwen headswap on clean vs CW-protected source, compare outputs."""
import os, numpy as np, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

BASE = "Qwen/Qwen-Image-Edit-2511"
TGT = "data/target.jpg"; SRC = "data/source.webp"
PROT = os.environ.get("PROT", "data/protected_source_cw.jpg")
TAG = os.environ.get("TAG", "")   # suffix for output filenames
PROMPT = ("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
          "and black dress. Keep image 1's background, lighting, and camera framing. "
          "One coherent photorealistic person.")

pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs", 1.0)

body = Image.open(TGT).convert("RGB")

def run(head_path, tag):
    head = Image.open(head_path).convert("RGB")
    out = pipe(image=[body, head], prompt=PROMPT, negative_prompt=" ",
               generator=torch.manual_seed(0), true_cfg_scale=4.0,
               num_inference_steps=40, num_images_per_prompt=1).images[0]
    out.save(f"results/result_{tag}.png")
    print(f"saved results/result_{tag}.png")
    return out

out_clean = run(SRC, "clean")
out_prot  = run(PROT, f"protected{TAG}")

# simple pixel-space comparison (resize all to 512)
def t(img): return torch.tensor(np.array(img.resize((512,512))).astype("float32")/255.).permute(2,0,1)
src = t(Image.open(SRC).convert("RGB")); tgt = t(body)
oc = t(out_clean); op = t(out_prot)
def l2(a,b): return (a-b).pow(2).mean().sqrt().item()
print("\n=== pixel L2 (lower = more similar) ===")
print(f"clean-output    vs source : {l2(oc,src):.4f}   vs target : {l2(oc,tgt):.4f}")
print(f"protected-output vs source: {l2(op,src):.4f}   vs target : {l2(op,tgt):.4f}")
print(f"protected vs clean output : {l2(op,oc):.4f}  (how much protection changed the swap)")
