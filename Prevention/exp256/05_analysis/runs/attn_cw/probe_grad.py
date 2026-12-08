# -*- coding: utf-8 -*-
"""어텐션 손실 항의 실현 가능성 프로브.
   재는 것: (1) 블록 K 조기중단 부분 포워드가 되는가 (2) 소스 픽셀까지 그래디언트가 흐르는가
            (3) 스텝당 시간·메모리 (4) 어텐션 A 가 섭동에 실제로 반응하는가
   사용: grad_probe.py <body.png> <head.png> <NBLOCK> <ITERS>
"""
import os, sys, math, re, time
import torch, numpy as np
from PIL import Image
from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    VAE_IMAGE_SIZE, CONDITION_IMAGE_SIZE, calculate_dimensions)

MODEL="Qwen/Qwen-Image-Edit-2511"
LORA_REPO="Alissonerdx/BFS-Best-Face-Swap"; LORA="bfs_head_v5_2511_original.safetensors"
PROMPT=("head_swap: start with Picture 1 as the base image, keeping its lighting, environment, "
 "and background. remove the head from Picture 1 completely and replace it with the head from "
 "Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the "
 "direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp "
 "details, 4k.  Describe the expression in Picture 1 and copy it to the new image.")
BODY,HEAD = sys.argv[1], sys.argv[2]
NBLOCK = int(sys.argv[3]) if len(sys.argv)>3 else 6
ITERS  = int(sys.argv[4]) if len(sys.argv)>4 else 5

from diffusers import QwenImageEditPlusPipeline
pipe=QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights(LORA_REPO, weight_name=LORA, adapter_name="bfs")
pipe.set_adapters("bfs",1.0); pipe.set_progress_bar_config(disable=True)
tr=pipe.transformer; vae=pipe.vae
tr.requires_grad_(False); vae.requires_grad_(False)
print(f"적재 완료. 블록 {len(tr.transformer_blocks)}개 중 {NBLOCK}개까지", flush=True)

class StopFwd(Exception):
    def __init__(self, val): self.val=val

STATE={}
def make_proc(idx, base):
    class Cap:
        def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                     encoder_hidden_states_mask=None, attention_mask=None,
                     image_rotary_emb=None, **kw):
            if idx < STATE["kmin"] or not STATE["on"]:
                return base(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                            encoder_hidden_states_mask=encoder_hidden_states_mask,
                            attention_mask=attention_mask, image_rotary_emb=image_rotary_emb, **kw)
            iq=attn.to_q(hidden_states).unflatten(-1,(attn.heads,-1))
            ik=attn.to_k(hidden_states).unflatten(-1,(attn.heads,-1))
            tq=attn.add_q_proj(encoder_hidden_states).unflatten(-1,(attn.heads,-1))
            tk=attn.add_k_proj(encoder_hidden_states).unflatten(-1,(attn.heads,-1))
            if attn.norm_q is not None: iq=attn.norm_q(iq)
            if attn.norm_k is not None: ik=attn.norm_k(ik)
            if attn.norm_added_q is not None: tq=attn.norm_added_q(tq)
            if attn.norm_added_k is not None: tk=attn.norm_added_k(tk)
            if image_rotary_emb is not None:
                imf,txf=image_rotary_emb
                iq=apply_rotary_emb_qwen(iq,imf,use_real=False); ik=apply_rotary_emb_qwen(ik,imf,use_real=False)
                tq=apply_rotary_emb_qwen(tq,txf,use_real=False); tk=apply_rotary_emb_qwen(tk,txf,use_real=False)
            q=torch.cat([tq,iq],1); k=torch.cat([tk,ik],1)
            st=encoder_hidden_states.shape[1]; ng=STATE["ngen"]; nb=STATE["nbody"]
            gq=q[:, st:st+ng]; H=gq.shape[2]; D=gq.shape[3]
            acc=0.0
            for h in range(H):     # 헤드별로 쪼개 메모리 억제
                a=((gq[0,:,h].float() @ k[0,:,h].float().T)/math.sqrt(D)).softmax(-1)
                acc = acc + a[:, st+ng+nb:].sum(-1).mean()
            A = acc / H
            STATE.setdefault("A", []).append(A)
            if idx >= STATE["kmax"]:
                raise StopFwd(STATE["A"])          # 조기 중단
            return base(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                        encoder_hidden_states_mask=encoder_hidden_states_mask,
                        attention_mask=attention_mask, image_rotary_emb=image_rotary_emb, **kw)
    return Cap()

procs=dict(tr.attn_processors); names=sorted(procs.keys(), key=lambda n: int(re.search(r"transformer_blocks\.(\d+)\.", n).group(1)))
tr.set_attn_processor({n:make_proc(i,procs[n]) for i,n in enumerate(names)})
STATE.update(kmin=2, kmax=NBLOCK-1, on=False)

body=Image.open(BODY).convert("RGB"); head=Image.open(HEAD).convert("RGB")
def dims(img):
    w,h=calculate_dimensions(VAE_IMAGE_SIZE, img.size[0]/img.size[1]); return w,h
bw,bh=dims(body); hw,hh=dims(head)
STATE.update(ngen=(bh//16)*(bw//16), nbody=(bh//16)*(bw//16))
print(f"생성/ body {STATE['ngen']} · head {(hh//16)*(hw//16)}", flush=True)

# 조건 선계산 (detach)
with torch.no_grad():
    cond=[]
    for img in (body, head):
        cw,ch = calculate_dimensions(CONDITION_IMAGE_SIZE, img.size[0]/img.size[1])
        cond.append(pipe.image_processor.resize(img, ch, cw))
    print(f"조건 이미지 {[c.size for c in cond]}", flush=True)
    pe, pem = pipe.encode_prompt(prompt=[PROMPT], image=cond, device="cuda", num_images_per_prompt=1)
    pe=pe.detach(); pem=None if pem is None else pem.detach()
    def enc(img, w, h):
        x=pipe.image_processor.preprocess(img, h, w).unsqueeze(2).to("cuda", torch.bfloat16)
        z=vae.encode(x).latent_dist.mode()
        m=torch.tensor(vae.config.latents_mean,device="cuda").view(1,-1,1,1,1)
        s=torch.tensor(vae.config.latents_std,device="cuda").view(1,-1,1,1,1)
        return ((z-m)/s)
    zb=enc(body,bw,bh).detach()
    g=torch.Generator(device="cuda").manual_seed(0)
    lat=torch.randn((1,16,1,bh//8,bw//8), generator=g, device="cuda", dtype=torch.bfloat16)
pack=lambda z: pipe._pack_latents(z, 1, z.shape[1], z.shape[3], z.shape[4])
img_shapes=[[(1,bh//16,bw//16),(1,bh//16,bw//16),(1,hh//16,hw//16)]]
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift, retrieve_timesteps
_seq = pack(lat).shape[1]
_mu = calculate_shift(_seq,
        pipe.scheduler.config.get("base_image_seq_len",256),
        pipe.scheduler.config.get("max_image_seq_len",4096),
        pipe.scheduler.config.get("base_shift",0.5),
        pipe.scheduler.config.get("max_shift",1.15))
_ts,_ = retrieve_timesteps(pipe.scheduler, 20, "cuda", sigmas=None, mu=_mu)
t0=_ts[0]
print(f"mu={_mu:.4f} seq={_seq}", flush=True)
print(f"타임스텝 {float(t0):.1f} (최고노이즈)", flush=True)

# 공격 변수: head 픽셀
x_head = pipe.image_processor.preprocess(head, hh, hw).to("cuda", torch.float32)
delta = torch.zeros_like(x_head, requires_grad=True)
opt = torch.optim.Adam([delta], lr=0.01)

def forward_A():
    xa = (x_head + delta).clamp(-1,1).unsqueeze(2).to(torch.bfloat16)
    zh = vae.encode(xa).latent_dist.mode()
    m=torch.tensor(vae.config.latents_mean,device="cuda").view(1,-1,1,1,1)
    s=torch.tensor(vae.config.latents_std,device="cuda").view(1,-1,1,1,1)
    zh=(zh-m)/s
    hs = torch.cat([pack(lat), pack(zb), pack(zh)], dim=1).to(torch.bfloat16)
    STATE["A"]=[]; STATE["on"]=True
    try:
        tr(hidden_states=hs, encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
           timestep=t0.expand(1)/1000, img_shapes=img_shapes, return_dict=False)
        raise RuntimeError("조기 중단이 안 걸렸다")
    except StopFwd as e:
        return torch.stack(e.val)
    finally:
        STATE["on"]=False

torch.cuda.reset_peak_memory_stats()
print(f"\n{'iter':>4s} {'A(블록평균)':>11s} {'|grad|':>10s} {'초':>6s}")
for it in range(ITERS):
    t=time.time()
    A=forward_A(); loss=A.mean()
    opt.zero_grad(); loss.backward(); gn=float(delta.grad.abs().mean()) if delta.grad is not None else float("nan")
    opt.step()
    print(f"{it:4d} {float(A.mean()):11.5f} {gn:10.3e} {time.time()-t:6.2f}", flush=True)
print(f"\n블록별 A: {[round(float(x),5) for x in A]}")
print(f"GPU 최대 {torch.cuda.max_memory_allocated()/2**30:.1f}GB")
