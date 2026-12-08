# -*- coding: utf-8 -*-
"""어텐션 교란 CW 공격 — Qwen-Image-Edit 헤드스왑.

생성 토큰(쿼리) → head 이미지 토큰(키) 의 어텐션 질량 A 를 손실에 직접 넣는다.
기존 인코더 공격(VAE/ArcFace)과 달리 모델이 참조를 읽는 경로를 끊는다.

  loss = ||delta||^2 + c * ( w_attn*hinge(A - tau_attn) + w_vae*hinge(s_vae - tau_vae) )
  hinge(x) = max(x, 0)

블록 0~1 은 생성 토큰이 자기 자신만 보므로(참조 0.4%) 블록 2 부터 센다.
마지막 포착 블록에서 예외로 조기 중단 → 60 블록 중 몇 개만 돈다.

필수: Blackwell(96GB). A6000 에는 안 들어간다(71.7GB).
"""
import os, sys, math, re, json, time, argparse
import torch, numpy as np
from PIL import Image
from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen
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
ap.add_argument("--pairs", required=True, help="pair_id,source(head),target(body) CSV")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--blocks", default="2,3,4,5", help="어텐션을 재는 블록(쉼표). 최댓값에서 조기중단")
ap.add_argument("--tau_attn", type=float, default=0.04)
ap.add_argument("--tau_vae",  type=float, default=1.1, help=">1 이면 VAE 항 사실상 끔")
ap.add_argument("--w_attn", type=float, default=1.0)
ap.add_argument("--w_vae",  type=float, default=0.0)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bsearch", type=int, default=6)
ap.add_argument("--c_init", type=float, default=1000.0)
ap.add_argument("--lr", type=float, default=0.01)
ap.add_argument("--seed", type=int, default=7730)
ap.add_argument("--eps_init", type=float, default=8.0, help="초기화 난수 반경(/255). 예산 아님")
ap.add_argument("--es_patience", type=int, default=20)
ap.add_argument("--log_every", type=int, default=25)
A_=ap.parse_args()
BLOCKS=sorted(int(x) for x in A_.blocks.split(","))
os.makedirs(A_.out_dir, exist_ok=True)
torch.manual_seed(A_.seed); np.random.seed(A_.seed)

from diffusers import QwenImageEditPlusPipeline
print("파이프라인 적재 중...", flush=True)
pipe=QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights(LORA_REPO, weight_name=LORA, adapter_name="bfs")
pipe.set_adapters("bfs",1.0); pipe.set_progress_bar_config(disable=True)
tr=pipe.transformer; vae=pipe.vae
tr.requires_grad_(False); vae.requires_grad_(False)
LM=torch.tensor(vae.config.latents_mean,device="cuda").view(1,-1,1,1,1)
LS=torch.tensor(vae.config.latents_std, device="cuda").view(1,-1,1,1,1)

class StopFwd(Exception):
    def __init__(self,v): self.v=v
STATE={"on":False}

def make_proc(idx, base):
    class Cap:
        def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                     encoder_hidden_states_mask=None, attention_mask=None,
                     image_rotary_emb=None, **kw):
            if (not STATE["on"]) or (idx not in BLOCKS):
                if STATE["on"] and idx > max(BLOCKS): raise StopFwd(STATE["A"])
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
            for h in range(H):
                a=((gq[0,:,h].float() @ k[0,:,h].float().T)/math.sqrt(D)).softmax(-1)
                acc = acc + a[:, st+ng+nb:].sum(-1).mean()
            STATE["A"].append(acc/H)
            if idx >= max(BLOCKS): raise StopFwd(STATE["A"])
            return base(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                        encoder_hidden_states_mask=encoder_hidden_states_mask,
                        attention_mask=attention_mask, image_rotary_emb=image_rotary_emb, **kw)
    return Cap()

procs=dict(tr.attn_processors)
names=sorted(procs.keys(), key=lambda n: int(re.search(r"transformer_blocks\.(\d+)\.", n).group(1)))
tr.set_attn_processor({n:make_proc(i,procs[n]) for i,n in enumerate(names)})
print(f"블록 {len(names)}개 · 포착 {BLOCKS} · 조기중단 {max(BLOCKS)}", flush=True)

pack=lambda z: pipe._pack_latents(z,1,z.shape[1],z.shape[3],z.shape[4])
def norm(z): return (z-LM)/LS

import csv
rows=list(csv.reader(open(A_.pairs)))[1:]
print(f"페어 {len(rows)}개\n", flush=True)

for pid, src_p, tgt_p in rows:
    outp=f"{A_.out_dir}/{pid}.png"
    if os.path.exists(outp) and os.path.exists(outp.replace(".png",".json")):
        print(f"[{pid}] 완료됨 — 건너뜀", flush=True); continue
    t_img0=time.time()
    head=Image.open(src_p).convert("RGB"); body=Image.open(tgt_p).convert("RGB")
    bw,bh=calculate_dimensions(VAE_IMAGE_SIZE, body.size[0]/body.size[1])
    hw,hh=calculate_dimensions(VAE_IMAGE_SIZE, head.size[0]/head.size[1])
    STATE.update(ngen=(bh//16)*(bw//16), nbody=(bh//16)*(bw//16))

    with torch.no_grad():
        cond=[]
        for im in (body, head):
            cw,ch=calculate_dimensions(CONDITION_IMAGE_SIZE, im.size[0]/im.size[1])
            cond.append(pipe.image_processor.resize(im, ch, cw))
        pe,pem=pipe.encode_prompt(prompt=[PROMPT], image=cond, device="cuda", num_images_per_prompt=1)
        pe=pe.detach(); pem=None if pem is None else pem.detach()
        xb=pipe.image_processor.preprocess(body,bh,bw).unsqueeze(2).to("cuda",torch.bfloat16)
        zb=norm(vae.encode(xb).latent_dist.mode()).detach()
        g=torch.Generator(device="cuda").manual_seed(0)
        lat=torch.randn((1,16,1,bh//8,bw//8),generator=g,device="cuda",dtype=torch.bfloat16)
        seq=pack(lat).shape[1]
        mu=calculate_shift(seq, pipe.scheduler.config.get("base_image_seq_len",256),
                           pipe.scheduler.config.get("max_image_seq_len",4096),
                           pipe.scheduler.config.get("base_shift",0.5),
                           pipe.scheduler.config.get("max_shift",1.15))
        ts,_=retrieve_timesteps(pipe.scheduler, 20, "cuda", sigmas=None, mu=mu)
        t0=ts[0]
        x_head=pipe.image_processor.preprocess(head,hh,hw).to("cuda",torch.float32)   # [-1,1]
        zh0=norm(vae.encode(x_head.unsqueeze(2).to(torch.bfloat16)).latent_dist.mode()).detach()
        phi0=zh0[:,:,0].flatten(1).float()
    img_shapes=[[(1,bh//16,bw//16),(1,bh//16,bw//16),(1,hh//16,hw//16)]]

    def forward(xa):
        zh=norm(vae.encode(xa.unsqueeze(2).to(torch.bfloat16)).latent_dist.mode())
        hs=torch.cat([pack(lat),pack(zb),pack(zh)],dim=1).to(torch.bfloat16)
        STATE["A"]=[]; STATE["on"]=True
        try:
            tr(hidden_states=hs, encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
               timestep=t0.expand(1)/1000, img_shapes=img_shapes, return_dict=False)
            raise RuntimeError("조기 중단 실패")
        except StopFwd as e:
            Av=torch.stack(e.v).mean()
        finally:
            STATE["on"]=False
        s_v=torch.nn.functional.cosine_similarity(zh[:,:,0].flatten(1).float(), phi0).mean()
        return Av, s_v

    # ── CW: w 를 tanh 로 묶어 무예산, c 이진탐색 ──────────────────────
    lo, hi, c = 0.0, float("inf"), A_.c_init
    best=None
    for rd in range(A_.bsearch):
        w=torch.atanh(((x_head+1)/2).clamp(1e-6,1-1e-6)*2-1).clone()
        w += (torch.rand_like(w)*2-1)*(A_.eps_init/255.0)
        w.requires_grad_(True)
        opt=torch.optim.Adam([w], lr=A_.lr)
        bad=0; prev=None; feas=False; bl2=None
        for it in range(A_.steps):
            xa=torch.tanh(w)*1.0                      # [-1,1]
            Av, s_v = forward(xa)
            d=(xa-x_head); l2=(d**2).sum()
            h_a=torch.clamp(Av-A_.tau_attn,min=0)
            h_v=torch.clamp(s_v-A_.tau_vae,min=0)
            loss=l2 + c*(A_.w_attn*h_a + A_.w_vae*h_v)
            opt.zero_grad(); loss.backward(); opt.step()
            ok=(float(h_a)<=1e-6) and (float(h_v)<=1e-6)
            if ok and (bl2 is None or float(l2)<bl2):
                bl2=float(l2); feas=True
                best=dict(x=xa.detach().clone(), A=float(Av), s_vae=float(s_v), c=c, round=rd, step=it)
            if it%A_.log_every==0:
                print(f"  [{pid}] r{rd} c={c:.0f} it{it:3d}  A={float(Av):.5f} "
                      f"s_vae={float(s_v):.3f} L2={float(l2):.1f} {'OK' if ok else ''}", flush=True)
            cur=float(loss)
            if prev is not None and cur>prev-1e-4: bad+=1
            else: bad=0
            prev=cur
            if bad>=A_.es_patience: break
        if feas: hi=c; c=(lo+hi)/2
        else:    lo=c; c=c*10 if hi==float("inf") else (lo+hi)/2
    if best is None:
        print(f"[{pid}] 제약 미달성 — 건너뜀", flush=True); continue
    xa=best["x"]
    arr=(((xa[0].permute(1,2,0).float().cpu().numpy()+1)/2)*255).round().clip(0,255).astype(np.uint8)
    Image.fromarray(arr).save(outp)
    orig=np.asarray(head.resize((hw,hh), Image.BICUBIC) if head.size!=(hw,hh) else head, dtype=np.float64)
    df=arr.astype(np.float64)-orig; mse=float((df**2).mean())
    rec=dict(sid=pid, A=best["A"], s_vae=best["s_vae"], c=best["c"], round=best["round"], step=best["step"],
             Linf=float(np.abs(df).max()), PSNR=10*math.log10(255**2/max(mse,1e-12)),
             W=hw, H=hh, blocks=BLOCKS, tau_attn=A_.tau_attn, tau_vae=A_.tau_vae,
             secs=round(time.time()-t_img0,1), args=vars(A_))
    json.dump(rec, open(outp.replace(".png",".json"),"w"), ensure_ascii=False, indent=1)
    print(f"[{pid}] 완료 A={rec['A']:.5f} Linf={rec['Linf']:.0f} PSNR={rec['PSNR']:.2f} "
          f"{rec['secs']:.0f}초", flush=True)
print("ATTN_CW_DONE", flush=True)
