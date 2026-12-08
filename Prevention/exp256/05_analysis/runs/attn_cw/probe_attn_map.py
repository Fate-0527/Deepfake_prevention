# -*- coding: utf-8 -*-
"""생성 토큰이 head 이미지의 어느 토큰을 보는가. 역전파 없음.
실제 QwenDoubleStreamAttnProcessor2_0 을 그대로 복제(QK RMSNorm + RoPE + [txt,img] 순서)하고,
생성 토큰 쿼리 행만, 헤드별로 나눠 계산해 메모리를 억제한다."""
import os, sys, math, re, json
import torch, numpy as np
from PIL import Image
from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

MODEL="Qwen/Qwen-Image-Edit-2511"
LORA_REPO="Alissonerdx/BFS-Best-Face-Swap"; LORA="bfs_head_v5_2511_original.safetensors"
PROMPT=("head_swap: start with Picture 1 as the base image, keeping its lighting, environment, "
 "and background. remove the head from Picture 1 completely and replace it with the head from "
 "Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the "
 "direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp "
 "details, 4k.  Describe the expression in Picture 1 and copy it to the new image.")
BODY, HEAD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NBLOCK = int(sys.argv[4]) if len(sys.argv)>4 else 6
os.makedirs(OUT, exist_ok=True)

from diffusers import QwenImageEditPlusPipeline
pipe=QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights(LORA_REPO, weight_name=LORA, adapter_name="bfs")
pipe.set_adapters("bfs",1.0); pipe.set_progress_bar_config(disable=True)
tr=pipe.transformer

CAP={}      # idx -> dict(mass=(txt,gen,body,head), hmap=np(ngen? no) )
GEO={}
def make_proc(idx, base):
    class Cap:
        def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                     encoder_hidden_states_mask=None, attention_mask=None,
                     image_rotary_emb=None, **kw):
            out = base(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                       encoder_hidden_states_mask=encoder_hidden_states_mask,
                       attention_mask=attention_mask, image_rotary_emb=image_rotary_emb, **kw)
            if idx in CAP: return out                     # CFG 2회 중 첫 호출만
            try:
                with torch.no_grad():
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
                        iq=apply_rotary_emb_qwen(iq,imf,use_real=False)
                        ik=apply_rotary_emb_qwen(ik,imf,use_real=False)
                        tq=apply_rotary_emb_qwen(tq,txf,use_real=False)
                        tk=apply_rotary_emb_qwen(tk,txf,use_real=False)
                    q=torch.cat([tq,iq],1); k=torch.cat([tk,ik],1)   # (B,L,H,D)
                    st=encoder_hidden_states.shape[1]
                    ng=GEO["ngen"]; nb=GEO["nbody"]; nh=GEO["nhead"]
                    gq=q[:, st:st+ng]                                 # 생성 토큰 쿼리만
                    B,Lq,H,D=gq.shape; L=k.shape[1]
                    acc=torch.zeros(4, dtype=torch.float64, device=q.device)
                    hmap=torch.zeros(nh, dtype=torch.float64, device=q.device)
                    for h in range(H):                                 # 헤드별로 쪼개 메모리 억제
                        a=(gq[0,:,h].float() @ k[0,:,h].float().T)/math.sqrt(D)
                        a=a.softmax(-1)
                        acc[0]+=a[:,:st].sum(-1).mean()
                        acc[1]+=a[:,st:st+ng].sum(-1).mean()
                        acc[2]+=a[:,st+ng:st+ng+nb].sum(-1).mean()
                        acc[3]+=a[:,st+ng+nb:].sum(-1).mean()
                        hmap += a[:,st+ng+nb:].mean(0).double()
                        del a
                    CAP[idx]={"mass":(acc/H).cpu().numpy().tolist(),
                              "hmap":(hmap/H).cpu().numpy()}
            except Exception as e:
                CAP[idx]={"err":f"{type(e).__name__}: {e}"}
            return out
    return Cap()

from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import VAE_IMAGE_SIZE, calculate_dimensions
body=Image.open(BODY).convert("RGB"); head=Image.open(HEAD).convert("RGB")
def toks(img):
    w,h=calculate_dimensions(VAE_IMAGE_SIZE, img.size[0]/img.size[1]); return (h//16)*(w//16),(h//16,w//16)
nb,sb=toks(body); nh,sh=toks(head)
GEO.update(ngen=nb, nbody=nb, nhead=nh)
print(f"생성 {nb}{sb} · body {nb}{sb} · head {nh}{sh}")

procs=dict(tr.attn_processors); names=sorted(procs.keys(), key=lambda n: int(re.search(r"transformer_blocks\.(\d+)\.", n).group(1)))
tr.set_attn_processor({n:(make_proc(i,procs[n]) if i<NBLOCK else procs[n]) for i,n in enumerate(names)})
print(f"블록 {len(names)}개 중 앞 {NBLOCK}개 포착")

with torch.no_grad():
    pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
         generator=torch.manual_seed(0), true_cfg_scale=4.0, num_inference_steps=20)

ok=[i for i in sorted(CAP) if "mass" in CAP[i]]
if not ok:
    print("포착 실패:", CAP); sys.exit(1)
print(f"\n생성 토큰이 보는 곳 (쿼리 평균, 합=1)")
print(f"{'블록':>4s} {'텍스트':>8s} {'생성':>8s} {'body':>8s} {'head':>8s}")
rows=[]
for i in ok:
    m=CAP[i]["mass"]; rows.append([i]+list(m))
    print(f"{i:4d} {m[0]:8.3f} {m[1]:8.3f} {m[2]:8.3f} {m[3]:8.3f}")
bad=[i for i in sorted(CAP) if "err" in CAP[i]]
if bad: print("실패 블록:", {i:CAP[i]['err'] for i in bad})

H2=np.mean([CAP[i]["hmap"] for i in ok],0).reshape(sh)
np.save(f"{OUT}/head_attn_map.npy", H2)
np.savez(f"{OUT}/head_attn_per_block.npz", **{f"b{i}": CAP[i]["hmap"].reshape(sh) for i in ok})
json.dump({"ngen":nb,"nbody":nb,"nhead":nh,"head_grid":list(sh),"rows":rows},
          open(f"{OUT}/attn_mass.json","w"), indent=1)
print(f"\nhead 지도 {sh}  min {H2.min():.2e}  max {H2.max():.2e}  집중도(상위10%/전체) "
      f"{np.sort(H2.ravel())[-int(.1*H2.size):].sum()/H2.sum():.3f}")
print(f"-> {OUT}/head_attn_map.npy")
print(f"GPU 최대 {torch.cuda.max_memory_allocated()/2**30:.1f}GB")
