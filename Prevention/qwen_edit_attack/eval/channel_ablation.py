import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""
C) Causal channel ablation (no gradients): which channel carries the source identity
in Qwen headswap — the VLM (semantic prompt_embeds) or the VAE (image_latents)?

We run the real pipeline 3 ways by substituting the SOURCE (head, image[2]) with the
TARGET in one channel at a time:
  - baseline : VLM(source), VAE(source)            -> normal swap
  - no_VLM_src : VLM(target), VAE(source)          -> if identity gone => VLM dominant
  - no_VAE_src : VLM(source), VAE(target)          -> if identity gone => VAE dominant
"""
import os, numpy as np, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    calculate_dimensions, CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE)

BASE=os.environ.get("BASE","Qwen/Qwen-Image-Edit-2511")
LORA_W=os.environ.get("LORA_W","bfs_head_v5_2511_original.safetensors")
MTAG=os.environ.get("MTAG","")   # model tag prefix for output files
TGT="data/target.jpg"; SRC="data/source.webp"
PROMPT=("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
        "and black dress. Keep image 1's background, lighting, and camera framing. "
        "One coherent photorealistic person.")

pipe=QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name=LORA_W, adapter_name="bfs")
pipe.set_adapters("bfs",1.0)

body=Image.open(TGT).convert("RGB"); head=Image.open(SRC).convert("RGB")

# substitute = TARGET content but at the HEAD's geometry, so vision-token counts match
# (otherwise prompt_embeds / latent seq lengths disagree -> transformer size mismatch).
sub_src = body.resize(head.size)                      # target content, head aspect/size
hr = head.size[0]/head.size[1]
cw,ch=calculate_dimensions(CONDITION_IMAGE_SIZE, hr)
cond_body=pipe.image_processor.resize(sub_src, ch, cw)
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, hr)
vae_body=pipe.image_processor.preprocess(sub_src, vh, vw).unsqueeze(2)

orig_ep=pipe.encode_prompt; orig_pl=pipe.prepare_latents
MODE={"ep":False,"pl":False}
def ep_sub(*, image, **kw):
    if MODE["ep"]: image=[image[0], cond_body]      # VLM head -> body
    return orig_ep(image=image, **kw)
def pl_sub(images,*a,**kw):
    if MODE["pl"]: images=[images[0], vae_body]      # VAE head -> body
    return orig_pl(images,*a,**kw)
pipe.encode_prompt=ep_sub; pipe.prepare_latents=pl_sub

def run(tag, ep, pl):
    MODE["ep"], MODE["pl"]=ep, pl
    out=pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
             generator=torch.manual_seed(0), true_cfg_scale=4.0,
             num_inference_steps=40, num_images_per_prompt=1).images[0]
    out.save(f"results/ablate_{MTAG}{tag}.png"); print(f"saved ablate_{MTAG}{tag}.png"); return out

o_base=run("baseline", False, False)
o_novlm=run("no_VLM_src", True,  False)   # VLM sees target, VAE sees source
o_novae=run("no_VAE_src", False, True)    # VLM sees source, VAE sees target

def t(im): return torch.tensor(np.array(im.resize((512,512))).astype("float32")/255.).permute(2,0,1)
src=t(head); tgt=t(body)
def l2(a,b): return (a-b).pow(2).mean().sqrt().item()
print("\n=== L2 to source / target (identity follows whichever it resembles) ===")
for tag,o in [("baseline",o_base),("no_VLM_src",o_novlm),("no_VAE_src",o_novae)]:
    print(f"{tag:<12} vs source={l2(t(o),src):.4f}  vs target={l2(t(o),tgt):.4f}")
