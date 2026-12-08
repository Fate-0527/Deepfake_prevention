# -*- coding: utf-8 -*-
"""주입 단 신호가 VAE 항과 독립인가 — 순전파 전용 게이트 프로브 (Qwen-Image-Edit 헤드스왑).

IDGuardian(scripts/IDGuardian_train.py) 의 A/B 를 옮긴다: z_t 를 고정하고 신원 조건만 교체.
역전파 없음. 원 논문의 잠재→픽셀 사상(score_star[:,:3])은 쓰지 않는다 — 크기만 잰다.
"""
import os, re, csv, json, time, argparse
import torch, numpy as np
from PIL import Image
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    VAE_IMAGE_SIZE, CONDITION_IMAGE_SIZE, calculate_dimensions, calculate_shift, retrieve_timesteps)

MODEL="Qwen/Qwen-Image-Edit-2511"
LORA_REPO="Alissonerdx/BFS-Best-Face-Swap"; LORA="bfs_head_v5_2511_original.safetensors"
PROMPT=("head_swap: start with Picture 1 as the base image, keeping its lighting, environment, "
 "and background. remove the head from Picture 1 completely and replace it with the head from "
 "Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the "
 "direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp "
 "details, 4k.  Describe the expression in Picture 1 and copy it to the new image.")

ap=argparse.ArgumentParser()
ap.add_argument("--cells", required=True, help="tag,path CSV (보호본 png). clean 포함")
ap.add_argument("--clean", required=True); ap.add_argument("--body", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--t_idx", default="0,5,10,15"); ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--steps", type=int, default=20)
A_=ap.parse_args()
TIDX=[int(x) for x in A_.t_idx.split(",")]; SEEDS=[int(x) for x in A_.seeds.split(",")]

from diffusers import QwenImageEditPlusPipeline
print("파이프라인 적재 중...", flush=True)
pipe=QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights(LORA_REPO, weight_name=LORA, adapter_name="bfs")
pipe.set_adapters("bfs",1.0); pipe.set_progress_bar_config(disable=True)
tr=pipe.transformer; vae=pipe.vae; tr.requires_grad_(False); vae.requires_grad_(False)
LM=torch.tensor(vae.config.latents_mean,device="cuda").view(1,-1,1,1,1)
LS=torch.tensor(vae.config.latents_std, device="cuda").view(1,-1,1,1,1)
pack=lambda z: pipe._pack_latents(z,1,z.shape[1],z.shape[3],z.shape[4])
norm=lambda z:(z-LM)/LS

head0=Image.open(A_.clean).convert("RGB"); body=Image.open(A_.body).convert("RGB")
bw,bh=calculate_dimensions(VAE_IMAGE_SIZE, body.size[0]/body.size[1])
hw,hh=calculate_dimensions(VAE_IMAGE_SIZE, head0.size[0]/head0.size[1])
img_shapes=[[(1,bh//16,bw//16),(1,bh//16,bw//16),(1,hh//16,hw//16)]]

def enc_head(p):
    im=Image.open(p).convert("RGB")
    x=pipe.image_processor.preprocess(im,hh,hw).unsqueeze(2).to("cuda",torch.bfloat16)
    return norm(vae.encode(x).latent_dist.mode())

with torch.no_grad():
    cond=[]
    for im in (body, head0):
        cw,ch=calculate_dimensions(CONDITION_IMAGE_SIZE, im.size[0]/im.size[1])
        cond.append(pipe.image_processor.resize(im, ch, cw))
    pe,pem=pipe.encode_prompt(prompt=[PROMPT], image=cond, device="cuda", num_images_per_prompt=1)
    pe=pe.detach(); pem=None if pem is None else pem.detach()
    xb=pipe.image_processor.preprocess(body,bh,bw).unsqueeze(2).to("cuda",torch.bfloat16)
    zb=norm(vae.encode(xb).latent_dist.mode()).detach()
    zh_clean=enc_head(A_.clean).detach()
    phi0=zh_clean[:,:,0].flatten(1).float()
    g0=torch.Generator(device="cuda").manual_seed(0)
    lat0=torch.randn((1,16,1,bh//8,bw//8),generator=g0,device="cuda",dtype=torch.bfloat16)
    SEQ=pack(lat0).shape[1]
    mu=calculate_shift(SEQ, pipe.scheduler.config.get("base_image_seq_len",256),
                       pipe.scheduler.config.get("max_image_seq_len",4096),
                       pipe.scheduler.config.get("base_shift",0.5),
                       pipe.scheduler.config.get("max_shift",1.15))
    ts,_=retrieve_timesteps(pipe.scheduler, A_.steps, "cuda", sigmas=None, mu=mu)
    sig=pipe.scheduler.sigmas.to("cuda")
print(f"gen 토큰 {SEQ} · 시점 {TIDX} · 시드 {SEEDS}", flush=True)

def fwd(zh, zt, i):
    hs=torch.cat([pack(zt),pack(zb),pack(zh)],dim=1).to(torch.bfloat16)
    o=tr(hidden_states=hs, encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
         timestep=ts[i].expand(1)/1000, img_shapes=img_shapes, return_dict=False)[0]
    return o[:,:SEQ].float()

# 1) 클린 조건으로 실제 궤적을 돌려 z_t 를 뽑는다 (시드별, CFG 끔)
traj={}
with torch.no_grad():
    for s in SEEDS:
        g=torch.Generator(device="cuda").manual_seed(s)
        z=torch.randn((1,16,1,bh//8,bw//8),generator=g,device="cuda",dtype=torch.bfloat16)
        for i in range(A_.steps):
            if i in TIDX: traj[(s,i)]=z.clone()
            v=fwd(zh_clean,z,i)
            v5=pipe._unpack_latents(v,bh,bw,pipe.vae_scale_factor).to(torch.bfloat16)
            z=(z.float()+(sig[i+1]-sig[i]).float()*v5.float()).to(torch.bfloat16)
print(f"궤적 확보 {len(traj)}개", flush=True)

# 2) v_clean 캐시 (전 칸 공통)
vc={}
with torch.no_grad():
    for (s,i),z in traj.items(): vc[(s,i)]=fwd(zh_clean,z,i)

cells=[(r[0],r[1]) for r in list(csv.reader(open(A_.cells)))[1:]]
res=[]
for tag,p in cells:
    t0=time.time()
    with torch.no_grad():
        zh=enc_head(p)
        s_vae=float(torch.nn.functional.cosine_similarity(zh[:,:,0].flatten(1).float(),phi0).mean())
        S,R=[],[]
        for (s,i),z in traj.items():
            va=fwd(zh,z,i); vcl=vc[(s,i)]
            S.append(float(torch.nn.functional.cosine_similarity(va.flatten(1),vcl.flatten(1)).mean()))
            R.append(float((va-vcl).norm()/vcl.norm()))
    res.append(dict(tag=tag, path=p, s_vae=s_vae,
                    s_inj=float(np.mean(S)), s_inj_sd=float(np.std(S)),
                    rel=float(np.mean(R)), rel_sd=float(np.std(R)), n=len(S)))
    print(f"{tag:14s} s_vae {s_vae:.4f}  s_inj {np.mean(S):.4f}±{np.std(S):.4f}  "
          f"rel {np.mean(R):.4f}  ({time.time()-t0:.0f}s)", flush=True)

json.dump(res, open(A_.out,"w"), ensure_ascii=False, indent=1)
print("->", A_.out, flush=True)
