import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""
CW null-edit protective perturbation against Qwen-Image-Edit headswap.

Goal: perturb the SOURCE (head reference, image[2]) so the conditioned flow model
reconstructs the SOURCE instead of performing the swap (output -> source = null-edit).

Surrogate (validated memory path, see pixelgrad_probe.py):
  - prompt_embeds (VLM) computed once, detached, VLM offloaded.
  - z0_src = VAE(clean source @ gen res)         # the output we WANT (fixed target)
  - target conditioning latent = VAE(target)     # fixed
  - perturbation delta lives on the source's conditioning image only.
  - per step (EOT over t): z_t = (1-s) z0_src + s*eps ; v = T(z_t, t, cond(delta)) ;
    z0_hat = z_t - s*v ; D = 1 - cos(z0_hat, z0_src)
  - CW: f = max(D - margin, -kappa) ; L = ||delta||_p + c * f ; Adam on w (delta = eps*tanh(w))

Run:
  CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python cw_nulledit_attack.py
"""
import os, gc, time, math
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    calculate_dimensions, calculate_shift, CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE)

DEV = "cuda:0"; torch.cuda.set_device(0); torch.cuda.init()
BASE = "Qwen/Qwen-Image-Edit-2511"

# ---- config ----
GEN = int(os.environ.get("GEN_RES", "256"))
COND = int(os.environ.get("COND_RES", "512"))
EPS = float(os.environ.get("EPS", str(16/255)))     # L-inf budget in [0,1] pixel space
STEPS = int(os.environ.get("STEPS", "30"))
LR = float(os.environ.get("LR", "0.01"))
C = float(os.environ.get("C", "10.0"))
MARGIN = float(os.environ.get("MARGIN", "0.0"))     # want D -> 0 (output == source)
KAPPA = float(os.environ.get("KAPPA", "0.0"))
RAND_INIT = 1e-2
SRC = os.environ.get("SRC", "data/source.webp")
TGT = os.environ.get("TGT", "data/target.jpg")
PROMPT = "Replace the person in image 1 with the person in image 2. Keep image 1's background."

def mem(tag):
    print(f"[mem] {tag:<30} peak={torch.cuda.max_memory_allocated()/1e9:5.1f}GB")

print(f"=== CW null-edit attack | gen{GEN}/cond{COND} eps{EPS:.3f} steps{STEPS} c{C} ===")
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
for m in [pipe.transformer, pipe.vae, pipe.text_encoder]:
    m.requires_grad_(False)
pipe.transformer.enable_gradient_checkpointing()
device = torch.device(DEV)
pipe._guidance_scale = 1.0; pipe._attention_kwargs = {}
ncl = pipe.transformer.config.in_channels // 4

body = Image.open(TGT).convert("RGB")
head = Image.open(SRC).convert("RGB")

# ---- stage 1: VLM -> prompt_embeds (detached), offload ----
pipe.text_encoder.to(device)
cond_imgs = [pipe.image_processor.resize(im, *calculate_dimensions(CONDITION_IMAGE_SIZE, im.size[0]/im.size[1])[::-1]) for im in [body, head]]
with torch.no_grad():
    prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
        image=cond_imgs, prompt=PROMPT, device=device, num_images_per_prompt=1, max_sequence_length=512)
prompt_embeds = prompt_embeds.detach()
pipe.text_encoder.to("cpu"); gc.collect(); torch.cuda.empty_cache()

# ---- stage 2: VAE on GPU -> fixed targets ----
pipe.vae.to(device)
def vae_pack(px):  # px: (1,3,1,H,W) in [-1,1]
    lat = pipe._encode_vae_image(image=px, generator=torch.manual_seed(0))
    h_, w_ = lat.shape[3:]
    return pipe._pack_latents(lat, 1, ncl, h_, w_), (h_, w_)

# target conditioning (image[1]), fixed
bw, bh = calculate_dimensions(VAE_IMAGE_SIZE, body.size[0]/body.size[1])
body_px = pipe.image_processor.preprocess(body, bh, bw).unsqueeze(2).to(device, torch.bfloat16)
with torch.no_grad():
    body_lat, (bhh, bww) = vae_pack(body_px)

# z0_src: clean source at GEN res = the desired output (fixed loss target)
gw, gh = GEN, GEN
src_gen_px = pipe.image_processor.preprocess(head, gh, gw).unsqueeze(2).to(device, torch.bfloat16)
with torch.no_grad():
    z0_src, (zhh, zww) = vae_pack(src_gen_px)
z0_src = z0_src.detach()

# source conditioning base (image[2]) at COND res — the perturbation lives here, in [0,1]
cw_, ch_ = calculate_dimensions(COND*COND, head.size[0]/head.size[1])
src_cond_01 = (pipe.image_processor.preprocess(head, ch_, cw_).unsqueeze(2).to(device, torch.bfloat16) * 0.5 + 0.5)  # ->[0,1]
src_cond_01 = src_cond_01.clamp(0, 1)
mem("after fixed-target encode")

# ---- stage 3: transformer co-resident ----
pipe.transformer.to(device)

# generation latent geometry (output = GEN res)
lh = 2 * (GEN // (pipe.vae_scale_factor * 2)); lw = 2 * (GEN // (pipe.vae_scale_factor * 2))
# img_shapes: [gen, target_cond, source_cond]
def cond_shape_of(px_hw):
    return (1, px_hw[0]//2, px_hw[1]//2)
# need source-cond latent spatial; do a throwaway encode shape (no grad) for img_shapes
with torch.no_grad():
    _hl, (shh, sww) = vae_pack(src_cond_01 * 2 - 1)
img_shapes = [[(1, lh//2, lw//2), (1, bhh//2, bww//2), (1, shh//2, sww//2)]]

mu = calculate_shift(lh//2 * lw//2, pipe.scheduler.config.get("base_image_seq_len",256),
                     pipe.scheduler.config.get("max_image_seq_len",4096),
                     pipe.scheduler.config.get("base_shift",0.5), pipe.scheduler.config.get("max_shift",1.15))
pipe.scheduler.set_timesteps(20, device=device, mu=mu)
sched_ts = pipe.scheduler.timesteps

def D_fn(a, b):
    return 1.0 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).mean()

# ---- CW optimization (single c; binary search can wrap this) ----
w = (torch.randn_like(src_cond_01) * RAND_INIT).requires_grad_(True)
opt = torch.optim.Adam([w], lr=LR)
best = {"D": 9, "delta": None, "linf": 0}
torch.cuda.reset_peak_memory_stats()
print(f"clean check: D(z0_src,z0_src)={D_fn(z0_src,z0_src).item():.4f}")

for step in range(STEPS):
    opt.zero_grad(set_to_none=True)
    delta = EPS * torch.tanh(w)
    x_adv01 = (src_cond_01 + delta).clamp(0, 1)
    x_adv = x_adv01 * 2 - 1                                  # ->[-1,1] for VAE
    head_lat, _ = vae_pack(x_adv)                            # in-graph
    image_latents = torch.cat([body_lat.detach(), head_lat], dim=1)

    # start from NOISE (true generation start) at a high sigma, EOT over the early steps.
    # 1-step prediction z0_hat reflects "what this conditioning will generate" -> push to source.
    t = sched_ts[torch.randint(0, 5, (1,)).item()]                   # high-sigma (early) steps
    sigma = (t / 1000).to(torch.bfloat16)
    z_t = torch.randn_like(z0_src)                                    # ~ generation start (sigma≈1)

    lmi = torch.cat([z_t, image_latents], dim=1)
    v = pipe.transformer(hidden_states=lmi, timestep=t.expand(1).to(torch.bfloat16)/1000,
                         guidance=None, encoder_hidden_states_mask=prompt_embeds_mask,
                         encoder_hidden_states=prompt_embeds, img_shapes=img_shapes,
                         attention_kwargs={}, return_dict=False)[0][:, :z_t.size(1)]
    z0_hat = z_t - sigma * v
    D = D_fn(z0_hat, z0_src)
    lp = delta.flatten().norm(p=2)
    f = torch.clamp(D - MARGIN, min=-KAPPA)
    loss = lp + C * f
    loss.backward()
    opt.step()

    with torch.no_grad():
        linf = (x_adv01 - src_cond_01).abs().max().item()
        if D.item() < best["D"]:
            best.update(D=D.item(), delta=delta.detach().clone(), linf=linf)
    if step % 5 == 0 or step == STEPS - 1:
        print(f"[step {step:03d}] D={D.item():.4f}  Lp={lp.item():.2f}  Linf={linf*255:.1f}/255  loss={loss.item():.3f}")

mem("after CW loop")
print(f"BEST D={best['D']:.4f}  Linf={best['linf']*255:.1f}/255")

# save protected source at its native resolution
with torch.no_grad():
    delta_full = F.interpolate(best["delta"][:, :, 0].float(), size=(head.size[1], head.size[0]), mode="bilinear")
    src_full = torch.tensor(__import__("numpy").array(head).transpose(2,0,1)[None]/255.0, dtype=torch.float32)
    prot = (src_full + delta_full.cpu()).clamp(0,1)
    Image.fromarray((prot[0].permute(1,2,0).numpy()*255).astype("uint8")).save("data/protected_source_cw.jpg")
print("saved: protected_source_cw.jpg")
