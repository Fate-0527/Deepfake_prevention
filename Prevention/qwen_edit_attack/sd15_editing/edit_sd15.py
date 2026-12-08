# -*- coding: utf-8 -*-
"""SD1.5 img2img 편집: clean + 각 방어(ours/pg/pgd) 보호본을 편집 → 교란 측정용 출력 저장.
공격자의 편집 시도를 시뮬레이션. 보호가 통하면 편집 출력이 깨짐. protect_image env.
Run: CUDA_VISIBLE_DEVICES=0 N=20 python edit_sd15.py
"""
import os, glob, torch
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline

DEV="cuda:0"; HERE=os.path.dirname(os.path.abspath(__file__))
N=int(os.environ.get("N","20"))
PROMPT=os.environ.get("PROMPT","a high quality photograph of a person")
STRENGTH=float(os.environ.get("STRENGTH","0.6")); GUIDE=7.5; STEPS=50
VARIANTS={"clean":"sources","ours":"protected_ours","ours_whole":"protected_ours_whole","pg":"protected_pg","pgd":"protected_pgd"}
for v in VARIANTS: os.makedirs(f"{HERE}/edits/{v}",exist_ok=True)

pipe=StableDiffusionImg2ImgPipeline.from_pretrained("runwayml/stable-diffusion-v1-5",torch_dtype=torch.float16,safety_checker=None).to(DEV)
pipe.set_progress_bar_config(disable=True)
print(f"[edit] prompt='{PROMPT}' strength={STRENGTH}",flush=True)

srcs=sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"{HERE}/sources/*.png"))[:N]
for i,sid in enumerate(srcs,1):
    for v,d in VARIANTS.items():
        ip=f"{HERE}/{d}/{sid}.png"; op=f"{HERE}/edits/{v}/{sid}.png"
        if not os.path.exists(ip) or os.path.exists(op): continue
        img=Image.open(ip).convert("RGB").resize((512,512))
        out=pipe(prompt=PROMPT, image=img, strength=STRENGTH, guidance_scale=GUIDE,
                 num_inference_steps=STEPS, generator=torch.manual_seed(0)).images[0]
        out.save(op)
    print(f"[{i}/{len(srcs)}] {sid} edited",flush=True)
print("SD15 EDIT DONE",flush=True)
