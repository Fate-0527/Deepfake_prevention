# -*- coding: utf-8 -*-
"""Exp 3: CelebA-HQ Qwen2511+BFS headswap — clean AND protected, per source.
Sharded (SHARD/NSHARDS) for multi-GPU/multi-host. Resumable (skip existing).
OFFLOAD=1 for A6000 (48GB, needs cpu offload), OFFLOAD=0 for Blackwell (96GB).

Dirs via env so it runs on either host:
  SRC_DIR  = clean sources (sources_celebahq)
  PROT_DIR = protected sources (protected_celebahq_qwen), files {id}_qwen.png
  BODY     = target/body image
  OUT_CLEAN, OUT_PROT = output dirs
Run (A6000 gpu0 of 4 shards):
  CUDA_VISIBLE_DEVICES=0 SHARD=0 NSHARDS=4 OFFLOAD=1 python celeba_study/swap_celebahq.py
"""
import os, glob, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

HERE=os.path.dirname(os.path.abspath(__file__))
DEF_ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
SRC_DIR =os.environ.get("SRC_DIR", os.path.join(HERE,"sources_celebahq"))
PROT_DIR=os.environ.get("PROT_DIR",os.path.join(HERE,"protected_celebahq_qwen"))
BODY    =os.environ.get("BODY",    DEF_ROOT+"data/target.jpg")
OUT_CLEAN=os.environ.get("OUT_CLEAN",os.path.join(HERE,"swaps_celebahq_clean"))
OUT_PROT =os.environ.get("OUT_PROT", os.path.join(HERE,"swaps_celebahq_prot"))
os.makedirs(OUT_CLEAN,exist_ok=True); os.makedirs(OUT_PROT,exist_ok=True)
SHARD=int(os.environ.get("SHARD","0")); NSHARDS=int(os.environ.get("NSHARDS","1"))
OFFLOAD=os.environ.get("OFFLOAD","1")=="1"
PSUF=os.environ.get("PROT_SUFFIX","_qwen")   # protected-file suffix (e.g. _qwen, _arcface)
PROMPT=("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
        "and black dress. Keep image 1's background, lighting, and camera framing. "
        "One coherent photorealistic person.")

# source ids for this shard
ids=sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SRC_DIR,"*.png")))
ids=[s for i,s in enumerate(ids) if i%NSHARDS==SHARD]
# build todo: (id, head_path, out_path, kind) skipping existing
todo=[]
for sid in ids:
    co=os.path.join(OUT_CLEAN,f"{sid}.png")
    if not os.path.exists(co): todo.append((sid,os.path.join(SRC_DIR,f"{sid}.png"),co,"clean"))
    pp=os.path.join(PROT_DIR,f"{sid}{PSUF}.png"); po=os.path.join(OUT_PROT,f"{sid}.png")
    if os.path.exists(pp) and not os.path.exists(po): todo.append((sid,pp,po,"prot"))
print(f"shard {SHARD}/{NSHARDS}: {len(ids)} sources, {len(todo)} swaps to do (offload={OFFLOAD})",flush=True)
if not todo: raise SystemExit(0)

pipe=QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
if OFFLOAD: pipe.enable_model_cpu_offload()
else: pipe=pipe.to("cuda")
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs",1.0)
body=Image.open(BODY).convert("RGB")
print("pipeline loaded",flush=True)

import time
for i,(sid,p,out,kind) in enumerate(todo,1):
    try:
        t0=time.time(); head=Image.open(p).convert("RGB")
        img=pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
                 generator=torch.manual_seed(0), true_cfg_scale=4.0,
                 num_inference_steps=20, num_images_per_prompt=1).images[0]
        img.save(out); print(f"[{i}/{len(todo)}] {kind} {sid} ({time.time()-t0:.0f}s)",flush=True)
    except Exception as e:
        print(f"[{i}/{len(todo)}] FAILED {kind} {sid}: {repr(e)[:120]}",flush=True)
print(f"SWAP CELEBAHQ DONE shard {SHARD}",flush=True)
