# -*- coding: utf-8 -*-
"""OmniGen2 (dual-channel VAE+MLLM) H2 test: VAE CW attack -> does the edit lose identity?"""
import os, sys, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/OmniGen2")
from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel

ROOT="/data2/deepfake/DeepFake_Prevention/Prevention"
SRC=f"{ROOT}/qwen_edit_attack/data/source.webp"
OUTD=f"{ROOT}/cross_model_ablation/results"
MP="OmniGen2/OmniGen2"; DEV="cuda:0"; DT=torch.bfloat16
W,H=768,1024                         # OmniGen2's processed input size for this source
EPS,STEPS,C=12/255,200,200.0
INSTR="Change the background to a snowy mountain, keep the person exactly the same."

pipe=OmniGen2Pipeline.from_pretrained(MP, torch_dtype=DT, trust_remote_code=True)
pipe.transformer=OmniGen2Transformer2DModel.from_pretrained(MP, subfolder="transformer", torch_dtype=DT)
pipe=pipe.to(DEV)

src=Image.open(SRC).convert("RGB").resize((W,H))
x01=torch.from_numpy(np.array(src).astype("float32")/255.).permute(2,0,1)[None].to(DEV)  # (1,3,H,W)

# ---- VAE CW attack (fp32 VAE) ----
vae=pipe.vae.float().eval(); vae.requires_grad_(False)
def lat(x): return vae.encode(x*2-1).latent_dist.mode()
with torch.no_grad(): z_clean=lat(x01).detach()
w=(torch.randn_like(x01)*0.8).requires_grad_(True)
opt=torch.optim.Adam([w],lr=0.01); best={"D":-1,"x":None,"linf":0}
t0=time.time()
for s in range(STEPS):
    opt.zero_grad(set_to_none=True)
    delta=EPS*torch.tanh(w); x_adv=(x01+delta).clamp(0,1)
    D=1-F.cosine_similarity(lat(x_adv).flatten(1), z_clean.flatten(1)).mean()
    (delta.flatten().norm(p=2)-C*D).backward(); opt.step()
    with torch.no_grad():
        linf=(x_adv-x01).abs().max().item()
        if D.item()>best["D"]: best.update(D=D.item(),x=x_adv.detach().clone(),linf=linf)
    if s%40==0 or s==STEPS-1: print(f"[{s:03d}] D(VAE)={D.item():.3f} Linf={linf*255:.1f}/255")
print(f"attack {time.time()-t0:.0f}s BEST D={best['D']:.3f} Linf={best['linf']*255:.1f}/255")
prot=Image.fromarray((best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()*255).round().astype("uint8"))
prot.save(f"{OUTD}/omnigen2_protected_input.png"); print("saved protected input", prot.size)

# ---- edit the protected source ----
pipe.vae.to(DT)
out=pipe(prompt=INSTR, input_images=[prot], width=1024, height=1024, num_inference_steps=50,
         text_guidance_scale=5.0, image_guidance_scale=2.0,
         generator=torch.Generator(DEV).manual_seed(0)).images[0]
out.save(f"{OUTD}/omnigen2_protected.png"); print("saved omnigen2_protected.png")
