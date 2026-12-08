import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
"""
Probe #2: does the SOURCE-PIXEL gradient path fit in memory?

For the real attack, gradient must reach source pixels:
    source_pixels -> VAE.encode -> head_latents -> transformer -> Tweedie -> loss
so the VAE must co-reside on GPU with the 40.9GB transformer (probe #1 had only
image_latents as a leaf, with the VAE offloaded).

Strategy:
  - VLM prompt_embeds precomputed once, detached (fixed conditioning; VLM offloaded).
  - body (target) latents encoded under no_grad (fixed).
  - head (source) encoded IN-GRAPH from a pixel leaf, so grad reaches the pixels.
  - VAE + transformer both on GPU. Report peak VRAM and whether pixel grad flows.
COND_RES (env) shrinks the source conditioning resolution to trade memory.
"""
import os, gc, time
import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    calculate_dimensions, calculate_shift, CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE)

DEV = "cuda:0"; torch.cuda.set_device(0); torch.cuda.init()
RES = int(os.environ.get("PROBE_RES", "384"))
COND_AREA = int(os.environ.get("COND_RES", "768")) ** 2   # source VAE-encode area
BASE = "Qwen/Qwen-Image-Edit-2511"

def mem(tag):
    print(f"[mem] {tag:<34} alloc={torch.cuda.memory_allocated()/1e9:6.2f}GB  peak={torch.cuda.max_memory_allocated()/1e9:6.2f}GB")

print(f"=== pixel-grad probe @ gen{RES}px / cond{int(COND_AREA**0.5)}px ===")
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
for m in [pipe.transformer, pipe.vae, pipe.text_encoder]:
    m.requires_grad_(False)
pipe.transformer.enable_gradient_checkpointing()
# NOTE: AutoencoderKLQwenImage does not support gradient checkpointing.

body = Image.open("data/target.jpg").convert("RGB")
head = Image.open("data/protected_source.jpg").convert("RGB") if os.path.exists("data/protected_source.jpg") else Image.open("data/source.webp").convert("RGB")
prompt = "Replace the person in image 1 with the person in image 2. Keep image 1's background."
H = W = RES; device = torch.device(DEV)
pipe._guidance_scale = 1.0; pipe._attention_kwargs = {}

# stage 1: VLM -> prompt_embeds (detached), then offload
pipe.text_encoder.to(device)
cond_images = [pipe.image_processor.resize(im, *calculate_dimensions(CONDITION_IMAGE_SIZE, im.size[0]/im.size[1])[::-1]) for im in [body, head]]
with torch.no_grad():
    prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(image=cond_images, prompt=prompt, device=device, num_images_per_prompt=1, max_sequence_length=512)
prompt_embeds = prompt_embeds.detach()
pipe.text_encoder.to("cpu"); gc.collect(); torch.cuda.empty_cache()
mem("VLM done (offloaded)")

# stage 2: VAE + transformer co-resident
pipe.vae.to(device); pipe.transformer.to(device)
ncl = pipe.transformer.config.in_channels // 4

# body (target) at full VAE size, no grad
bw, bh = calculate_dimensions(VAE_IMAGE_SIZE, body.size[0]/body.size[1])
body_px = pipe.image_processor.preprocess(body, bh, bw).unsqueeze(2).to(device, torch.bfloat16)
# head (source) at COND_AREA, IN-GRAPH from a pixel leaf
hw, hh = calculate_dimensions(COND_AREA, head.size[0]/head.size[1])
head_px = pipe.image_processor.preprocess(head, hh, hw).unsqueeze(2).to(device, torch.bfloat16)
head_px = head_px.clone().requires_grad_(True)            # <-- the variable we differentiate

def enc_pack(px, grad):
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        lat = pipe._encode_vae_image(image=px, generator=torch.manual_seed(0))
        h_, w_ = lat.shape[3:]
        return pipe._pack_latents(lat, 1, ncl, h_, w_), (h_, w_)

torch.cuda.reset_peak_memory_stats()
body_lat, (bhh, bww) = enc_pack(body_px, grad=False)
head_lat, (hhh, hww) = enc_pack(head_px, grad=True)
image_latents = torch.cat([body_lat.detach(), head_lat], dim=1)
mem("after VAE encode (head in-graph)")

# noise latents for generation
lh = 2 * (H // (pipe.vae_scale_factor * 2)); lw = 2 * (W // (pipe.vae_scale_factor * 2))
latents = pipe._pack_latents(torch.randn(1,1,ncl,lh,lw, device=device, dtype=torch.bfloat16), 1, ncl, lh, lw)

img_shapes = [[(1, lh//2, lw//2), (1, bhh//2, bww//2), (1, hhh//2, hww//2)]]
mu = calculate_shift(latents.shape[1], pipe.scheduler.config.get("base_image_seq_len",256), pipe.scheduler.config.get("max_image_seq_len",4096), pipe.scheduler.config.get("base_shift",0.5), pipe.scheduler.config.get("max_shift",1.15))
pipe.scheduler.set_timesteps(20, device=device, mu=mu)
t = pipe.scheduler.timesteps[10]; sigma = (t/1000).to(torch.bfloat16)

lmi = torch.cat([latents, image_latents], dim=1)
timestep = t.expand(1).to(torch.bfloat16)
t0 = time.time()
v = pipe.transformer(hidden_states=lmi, timestep=timestep/1000, guidance=None,
    encoder_hidden_states_mask=prompt_embeds_mask, encoder_hidden_states=prompt_embeds,
    img_shapes=img_shapes, attention_kwargs={}, return_dict=False)[0][:, :latents.size(1)]
z0_hat = latents - sigma * v
loss = (z0_hat.float()**2).mean()
loss.backward()
torch.cuda.synchronize(); dt = time.time()-t0
mem("after 1-step fwd+bwd")
print(f"grad on SOURCE PIXELS: {'OK' if head_px.grad is not None else 'NONE'} | absmean={head_px.grad.abs().mean().item():.3e}")
print(f"time: {dt:.1f}s")
print("=== PIXEL-GRAD PROBE PASSED ===")
