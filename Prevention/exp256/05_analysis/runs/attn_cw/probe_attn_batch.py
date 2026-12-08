# -*- coding: utf-8 -*-
"""여러 (body, head) 쌍의 head-어텐션 지도를 한 번의 모델 적재로 뽑는다.
   사용: attn_batch.py <pairs.tsv> <out_dir> [NBLOCK]
   pairs.tsv:  tag <TAB> body.png <TAB> head.png
"""
import os, sys, math, re, json
import torch, numpy as np
from PIL import Image
from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import VAE_IMAGE_SIZE, calculate_dimensions

MODEL="Qwen/Qwen-Image-Edit-2511"
LORA_REPO="Alissonerdx/BFS-Best-Face-Swap"; LORA="bfs_head_v5_2511_original.safetensors"
PROMPT=("head_swap: start with Picture 1 as the base image, keeping its lighting, environment, "
 "and background. remove the head from Picture 1 completely and replace it with the head from "
 "Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the "
 "direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp "
 "details, 4k.  Describe the expression in Picture 1 and copy it to the new image.")
PAIRS, OUT = sys.argv[1], sys.argv[2]
NBLOCK = int(sys.argv[3]) if len(sys.argv)>3 else 10
os.makedirs(OUT, exist_ok=True)

from diffusers import QwenImageEditPlusPipeline
pipe=QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights(LORA_REPO, weight_name=LORA, adapter_name="bfs")
pipe.set_adapters("bfs",1.0); pipe.set_progress_bar_config(disable=True)
tr=pipe.transformer

CAP={}; GEO={}
def make_proc(idx, base):
    class Cap:
        def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                     encoder_hidden_states_mask=None, attention_mask=None,
                     image_rotary_emb=None, **kw):
            out=base(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                     encoder_hidden_states_mask=encoder_hidden_states_mask,
                     attention_mask=attention_mask, image_rotary_emb=image_rotary_emb, **kw)
            if idx in CAP: return out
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
                        iq=apply_rotary_emb_qwen(iq,imf,use_real=False); ik=apply_rotary_emb_qwen(ik,imf,use_real=False)
                        tq=apply_rotary_emb_qwen(tq,txf,use_real=False); tk=apply_rotary_emb_qwen(tk,txf,use_real=False)
                    q=torch.cat([tq,iq],1); k=torch.cat([tk,ik],1)
                    st=encoder_hidden_states.shape[1]; ng=GEO["ngen"]; nb=GEO["nbody"]; nh=GEO["nhead"]
                    gq=q[:, st:st+ng]; _,Lq,H,D=gq.shape
                    acc=torch.zeros(4,dtype=torch.float64,device=q.device)
                    hmap=torch.zeros(nh,dtype=torch.float64,device=q.device)
                    for h in range(H):
                        a=((gq[0,:,h].float() @ k[0,:,h].float().T)/math.sqrt(D)).softmax(-1)
                        acc[0]+=a[:,:st].sum(-1).mean(); acc[1]+=a[:,st:st+ng].sum(-1).mean()
                        acc[2]+=a[:,st+ng:st+ng+nb].sum(-1).mean(); acc[3]+=a[:,st+ng+nb:].sum(-1).mean()
                        hmap+=a[:,st+ng+nb:].mean(0).double(); del a
                    CAP[idx]={"mass":(acc/H).cpu().numpy(),"hmap":(hmap/H).cpu().numpy()}
            except Exception as e:
                CAP[idx]={"err":f"{type(e).__name__}: {e}"}
            return out
    return Cap()

procs=dict(tr.attn_processors); names=sorted(procs.keys(), key=lambda n: int(re.search(r"transformer_blocks\.(\d+)\.", n).group(1)))
tr.set_attn_processor({n:(make_proc(i,procs[n]) if i<NBLOCK else procs[n]) for i,n in enumerate(names)})
print(f"블록 {len(names)}개 중 앞 {NBLOCK}개 포착", flush=True)

def toks(img):
    w,h=calculate_dimensions(VAE_IMAGE_SIZE, img.size[0]/img.size[1]); return (h//16)*(w//16),(h//16,w//16)

summary={}
for line in open(PAIRS):
    line=line.strip()
    if not line or line.startswith("#"): continue
    tag,bp,hp=line.split("\t")
    body=Image.open(bp).convert("RGB"); head=Image.open(hp).convert("RGB")
    nb,sb=toks(body); nh,sh=toks(head)
    GEO.update(ngen=nb,nbody=nb,nhead=nh); CAP.clear()
    with torch.no_grad():
        pipe(image=[body,head], prompt=PROMPT, negative_prompt=" ",
             generator=torch.manual_seed(0), true_cfg_scale=4.0, num_inference_steps=20)
    ok=[i for i in sorted(CAP) if "mass" in CAP[i]]
    if not ok:
        print(f"[{tag}] 포착 실패", flush=True); continue
    np.savez(f"{OUT}/{tag}.npz",
             **{f"b{i}":CAP[i]["hmap"].reshape(sh) for i in ok},
             mass=np.stack([CAP[i]["mass"] for i in ok]), grid=np.array(sh))
    mh=float(np.mean([CAP[i]["mass"][3] for i in ok if i>=2]))
    print(f"[{tag}] head 격자 {sh}  블록2+ head 질량 {mh:.3f}", flush=True)
    summary[tag]={"head_mass_b2plus":mh,"grid":list(sh)}
json.dump(summary, open(f"{OUT}/summary.json","w"), indent=1)
print(f"\n-> {OUT}  ({len(summary)}쌍)")
print(f"GPU 최대 {torch.cuda.max_memory_allocated()/2**30:.1f}GB")
