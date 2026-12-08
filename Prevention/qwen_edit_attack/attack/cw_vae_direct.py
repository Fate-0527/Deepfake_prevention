import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""
CW direct VAE-encoder attack (resolution-faithful) for Qwen-Image-Edit headswap defense.

Channel ablation proved the FACE IDENTITY is carried by the VAE channel. So we corrupt the
source's VAE latent directly (untargeted: push far from the clean latent). No transformer,
no VLM, no Tweedie — cheap (VAE is 127M) so we can afford many steps + native resolution.

RESOLUTION FIDELITY (the key fix): optimize delta at the EXACT size the pipeline encodes
the source (calculate_dimensions(VAE_IMAGE_SIZE, head_ratio)), and save the protected image
as PNG at that exact pixel size, so the pipeline's reload+preprocess does NO resampling and
delta survives intact (jpg would also damage delta -> we use PNG, lossless).

Run:
  CUDA_VISIBLE_DEVICES=0 python attack/cw_vae_direct.py
"""
import gc, time
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, VAE_IMAGE_SIZE

DEV = "cuda:0"; torch.cuda.set_device(0)
BASE = "Qwen/Qwen-Image-Edit-2511"

# ---- config ----
EPS    = float(_os.environ.get("EPS", str(12/255)))   # L-inf budget, [0,1] pixel space
STEPS  = int(_os.environ.get("STEPS", "200"))
LR     = float(_os.environ.get("LR", "0.01"))
C      = float(_os.environ.get("C", "20.0"))
MARGIN = float(_os.environ.get("MARGIN", "1.0"))      # want 1-cos >= 1.0 (orthogonal latent)
KAPPA  = float(_os.environ.get("KAPPA", "0.05"))
RAND_INIT = float(_os.environ.get("RAND_INIT", "0.8"))  # large w init to escape the cos=1 gradient plateau
SRC = _os.environ.get("SRC", "data/source.webp")
OUT = _os.environ.get("OUT", "data/protected_source_vae.png")

print(f"=== CW direct VAE attack | eps{EPS:.3f} steps{STEPS} c{C} ===")
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
vae = pipe.vae.to(DEV).float().eval()           # float32 for clean gradients (bf16 grads too coarse)
vae.requires_grad_(False)

head = Image.open(SRC).convert("RGB")
vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, head.size[0]/head.size[1])
print(f"optimizing at pipeline VAE resolution: {vw}x{vh}")

# clean source at the exact pipeline resolution, [0,1], float32
x01 = (pipe.image_processor.preprocess(head, vh, vw).to(DEV, torch.float32) * 0.5 + 0.5).clamp(0, 1)  # (1,3,vh,vw)

def encode(x01_):
    x = (x01_ * 2 - 1).unsqueeze(2)                    # ->[-1,1], (1,3,1,vh,vw)
    return vae.encode(x).latent_dist.mode()

with torch.no_grad():
    z_clean = encode(x01).detach()

def D_fn(za, zc):
    return 1.0 - F.cosine_similarity(za.float().flatten(1), zc.float().flatten(1)).mean()

# CW: maximize latent distance (untargeted) with minimal Lp perturbation
w = (torch.randn_like(x01) * RAND_INIT).requires_grad_(True)
opt = torch.optim.Adam([w], lr=LR)
best = {"D": -1, "x": None, "linf": 0}
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
for step in range(STEPS):
    opt.zero_grad(set_to_none=True)
    delta = EPS * torch.tanh(w)
    x_adv = (x01 + delta).clamp(0, 1)
    z_adv = encode(x_adv)
    D = D_fn(z_adv, z_clean)                            # want large
    lp = delta.flatten().norm(p=2)
    f = torch.clamp(MARGIN - D, min=-KAPPA)             # push D up to MARGIN
    loss = lp + C * f
    loss.backward(); opt.step()
    with torch.no_grad():
        linf = (x_adv - x01).abs().max().item()
        if D.item() > best["D"]:
            best.update(D=D.item(), x=x_adv.detach().clone(), linf=linf)
    if step % 25 == 0 or step == STEPS-1:
        print(f"[step {step:03d}] D(1-cos)={D.item():.4f}  Lp={lp.item():.1f}  Linf={linf*255:.1f}/255")

print(f"peak VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB  time={time.time()-t0:.0f}s")
print(f"BEST D={best['D']:.4f}  Linf={best['linf']*255:.1f}/255")

# save protected source at EXACT pipeline resolution, lossless PNG (no resize, no jpeg loss)
xb = best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
Image.fromarray((xb*255).round().astype("uint8")).save(OUT)
print(f"saved {OUT}  ({vw}x{vh}, PNG)")
