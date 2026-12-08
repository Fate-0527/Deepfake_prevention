# -*- coding: utf-8 -*-
"""PROOF that reaching the ablation's z_tgt via a source-pixel perturbation REQUIRES
repainting the source INTO the target. Minimize ||VAE(x_src+delta) - z_tgt||^2 over the
WHOLE latent (all positions), delta over the whole image, with a LARGE budget. The
resulting 'protected' image should converge to the TARGET image itself -> the only
source-perturbation that reaches the target latent is delta ~= (x_tgt - x_src).
Saves protected/demo_repaint_eps{NNN}.png for a few budgets so you can SEE the transition.
Run: CUDA_VISIBLE_DEVICES=0 python target_preserve/demo_repaint.py
"""
import os, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLQwenImage
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV="cuda:0"; torch.cuda.set_device(0)
ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
HERE=os.path.dirname(os.path.abspath(__file__))
EPS_LIST=[int(x) for x in os.environ.get("EPS_LIST","16,64,255").split(",")]  # /255 ; 255 = unconstrained
STEPS=int(os.environ.get("STEPS","400")); LR=0.02
os.makedirs(os.path.join(HERE,"protected"),exist_ok=True)

vae=AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
src=Image.open(ROOT+"data/source.webp").convert("RGB")
tgt=Image.open(ROOT+"data/target.jpg").convert("RGB")
vw,vh=calculate_dimensions(VAE_IMAGE_SIZE, src.size[0]/src.size[1])
def to01(pil): return torch.from_numpy(np.array(pil.resize((vw,vh))).astype("float32")/255.).permute(2,0,1)[None].to(DEV)
x01=to01(src); xt01=to01(tgt.resize(src.size))
def lat(x): return vae.encode((x*2-1).unsqueeze(2)).latent_dist.mode()
with torch.no_grad(): z_tgt=lat(xt01).detach()

def run(eps_int):
    EPS=eps_int/255.
    w=(torch.randn_like(x01)*1e-2).requires_grad_(True)
    opt=torch.optim.Adam([w],lr=LR); t0=time.time()
    for s in range(STEPS):
        opt.zero_grad(set_to_none=True)
        delta=EPS*torch.tanh(w)                 # WHOLE image, no face confinement
        x_adv=(x01+delta).clamp(0,1)
        loss=F.mse_loss(lat(x_adv), z_tgt)      # match the WHOLE latent to target
        loss.backward(); opt.step()
    with torch.no_grad():
        x_adv=(x01+EPS*torch.tanh(w)).clamp(0,1)
        linf=(x_adv-x01).abs().max().item()*255
        # how close is the protected image to the TARGET image (pixels)?
        px_to_tgt=(x_adv-xt01).abs().mean().item()*255
        px_to_src=(x_adv-x01).abs().mean().item()*255
    xb=x_adv[0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
    out=os.path.join(HERE,"protected",f"demo_repaint_eps{eps_int:03d}.png")
    Image.fromarray((xb*255).round().astype("uint8")).save(out)
    print(f"eps={eps_int:3d}/255  Linf={linf:5.1f}  meanL1->target={px_to_tgt:5.1f}  ->source={px_to_src:5.1f}  loss={loss.item():.4f}  {time.time()-t0:.0f}s  {os.path.basename(out)}", flush=True)

print("(smaller meanL1->target = the protected image is turning INTO the target)", flush=True)
for e in EPS_LIST: run(e)
print("DONE", flush=True)
