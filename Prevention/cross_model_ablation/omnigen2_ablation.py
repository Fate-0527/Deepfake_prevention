# -*- coding: utf-8 -*-
"""OmniGen2 no_VAE ablation: images enter ONLY via VAE (prepare_image). Two-image swap,
then substitute source->target in the VAE input, see if the face follows the VAE."""
import os, sys, torch
from PIL import Image
sys.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/OmniGen2")
from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel

ROOT="/data2/deepfake/DeepFake_Prevention/Prevention"
OUTD=f"{ROOT}/cross_model_ablation/results"; os.makedirs(OUTD, exist_ok=True)
MP="OmniGen2/OmniGen2"; DEV="cuda:0"; DT=torch.bfloat16
INSTR="Replace the face of the woman in image 1 with the face of the woman in image 2."

pipe=OmniGen2Pipeline.from_pretrained(MP, torch_dtype=DT, trust_remote_code=True)
pipe.transformer=OmniGen2Transformer2DModel.from_pretrained(MP, subfolder="transformer", torch_dtype=DT)
pipe=pipe.to(DEV)

body=Image.open(f"{ROOT}/qwen_edit_attack/data/target.jpg").convert("RGB")   # image1
head=Image.open(f"{ROOT}/qwen_edit_attack/data/source.webp").convert("RGB")  # image2 (source)
sub_head=body.resize(head.size)   # target content at source size (VAE substitute)

# monkeypatch VAE image path
orig_pi=pipe.prepare_image
SUB={"on":False}
def pi_sub(images=None,*a,**kw):
    if SUB["on"] and images is not None:
        images=[images[0], sub_head]   # image2(source) -> target content
    return orig_pi(images=images,*a,**kw)
pipe.prepare_image=pi_sub

def run(tag, sub):
    SUB["on"]=sub
    out=pipe(prompt=INSTR, input_images=[body, head], width=1024, height=1024,
             num_inference_steps=50, text_guidance_scale=5.0, image_guidance_scale=2.0,
             generator=torch.Generator(DEV).manual_seed(0)).images[0]
    out.save(f"{OUTD}/omnigen2_ablate_{tag}.png"); print(f"saved omnigen2_ablate_{tag}.png")

run("baseline", False)     # VAE sees [target, source]
run("no_VAE",   True)      # VAE sees [target, target]
print("done")
