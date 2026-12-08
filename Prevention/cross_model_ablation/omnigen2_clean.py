# -*- coding: utf-8 -*-
"""OmniGen2 clean run — confirm the pipeline generates an identity-preserving edit."""
import os, sys, torch
from PIL import Image
sys.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/OmniGen2")
from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel

ROOT="/data2/deepfake/DeepFake_Prevention/Prevention"
SRC=f"{ROOT}/qwen_edit_attack/data/source.webp"
OUTD=f"{ROOT}/cross_model_ablation/results"; os.makedirs(OUTD, exist_ok=True)
MP="OmniGen2/OmniGen2"; DEV="cuda:0"; DT=torch.bfloat16

print("loading OmniGen2...")
pipe=OmniGen2Pipeline.from_pretrained(MP, torch_dtype=DT, trust_remote_code=True)
pipe.transformer=OmniGen2Transformer2DModel.from_pretrained(MP, subfolder="transformer", torch_dtype=DT)
pipe=pipe.to(DEV)

src=Image.open(SRC).convert("RGB")
out=pipe(prompt="Change the background to a snowy mountain, keep the person exactly the same.",
         input_images=[src], width=1024, height=1024, num_inference_steps=50,
         text_guidance_scale=5.0, image_guidance_scale=2.0,
         generator=torch.Generator(DEV).manual_seed(0)).images[0]
out.save(f"{OUTD}/omnigen2_clean.png"); print("saved omnigen2_clean.png", out.size)
