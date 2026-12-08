import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
"""
Feasibility probe: full N-step denoising loop (with CFG, matching the REAL swap call:
true_cfg_scale=4.0, negative_prompt=" ") backpropagated all the way to image_latents.
Measures peak VRAM and wall time for ONE full forward+backward. If this OOMs or is
absurdly slow at reduced N/res, scale down before committing to a real attack loop.

Run: CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     PROBE_STEPS=6 PROBE_RES=256 python probe/full_denoise_memprobe.py
"""
import os, gc, time
import numpy as np
import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    calculate_dimensions, calculate_shift, retrieve_timesteps, CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE)

DEV = "cuda:0"; torch.cuda.set_device(0); torch.cuda.init()
BASE = "Qwen/Qwen-Image-Edit-2511"
N_STEPS = int(os.environ.get("PROBE_STEPS", "6"))
RES = int(os.environ.get("PROBE_RES", "256"))
CFG = float(os.environ.get("PROBE_CFG", "4.0"))

def mem(tag):
    a = torch.cuda.memory_allocated()/1e9; p = torch.cuda.max_memory_allocated()/1e9
    print(f"[mem] {tag:<32} alloc={a:6.2f}GB  peak={p:6.2f}GB", flush=True)

print(f"=== full-denoise probe: {N_STEPS} steps (CFG={CFG}) @ {RES}px ===", flush=True)
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
for m in [pipe.transformer, pipe.vae, pipe.text_encoder]:
    m.requires_grad_(False)
pipe.transformer.enable_gradient_checkpointing()
device = torch.device(DEV)
pipe._attention_kwargs = {}

body = Image.open("data/target.jpg").convert("RGB")
head = Image.open("data/source.webp").convert("RGB")
PROMPT = ("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
          "and black dress. Keep image 1's background, lighting, and camera framing. "
          "One coherent photorealistic person.")
NEG = " "

# ---- stage 1: VLM -> cond + uncond prompt_embeds (detached), offload ----
pipe.text_encoder.to(device)
cond_images = [pipe.image_processor.resize(im, *calculate_dimensions(CONDITION_IMAGE_SIZE, im.size[0]/im.size[1])[::-1]) for im in [body, head]]
with torch.no_grad():
    prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
        image=cond_images, prompt=PROMPT, device=device, num_images_per_prompt=1, max_sequence_length=512)
    neg_prompt_embeds, neg_prompt_embeds_mask = pipe.encode_prompt(
        image=cond_images, prompt=NEG, device=device, num_images_per_prompt=1, max_sequence_length=512)
prompt_embeds = prompt_embeds.detach()
prompt_embeds_mask = prompt_embeds_mask.detach() if prompt_embeds_mask is not None else None
neg_prompt_embeds = neg_prompt_embeds.detach()
neg_prompt_embeds_mask = neg_prompt_embeds_mask.detach() if neg_prompt_embeds_mask is not None else None
mem("after VLM (both prompts)")
pipe.text_encoder.to("cpu"); gc.collect(); torch.cuda.empty_cache()

# ---- stage 2: VAE on GPU -> image_latents (grad target) + init noise latents ----
pipe.vae.to(device)
H = W = RES
H = H // (pipe.vae_scale_factor*2) * (pipe.vae_scale_factor*2)
W = W // (pipe.vae_scale_factor*2) * (pipe.vae_scale_factor*2)
vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, head.size[0]/head.size[1])
bw, bh = calculate_dimensions(VAE_IMAGE_SIZE, body.size[0]/body.size[1])
# scale vae sizes down proportionally to keep the probe cheap, matching RES budget roughly
scale = (RES / max(vw, vh))
vw, vh = int(vw*scale)//16*16, int(vh*scale)//16*16
bw, bh = int(bw*scale)//16*16, int(bh*scale)//16*16
body_px = pipe.image_processor.preprocess(body, bh, bw).unsqueeze(2).to(device, torch.bfloat16)
head_px = pipe.image_processor.preprocess(head, vh, vw).unsqueeze(2).to(device, torch.bfloat16)
ncl = pipe.transformer.config.in_channels // 4
with torch.no_grad():
    latents, image_latents = pipe.prepare_latents(
        [body_px, head_px], 1, ncl, H, W, prompt_embeds.dtype, device, torch.manual_seed(0), None)
mem("after VAE encode")
pipe.vae.to(device)  # keep VAE resident, we'll decode at the end too

img_shapes = [[
    (1, H // pipe.vae_scale_factor // 2, W // pipe.vae_scale_factor // 2),
    (1, bh // pipe.vae_scale_factor // 2, bw // pipe.vae_scale_factor // 2),
    (1, vh // pipe.vae_scale_factor // 2, vw // pipe.vae_scale_factor // 2),
]]

# ---- stage 3: transformer on GPU, full N-step loop WITH grad to image_latents ----
pipe.transformer.to(device)
mem("after transformer load")

image_seq_len = latents.shape[1]
mu = calculate_shift(image_seq_len,
    pipe.scheduler.config.get("base_image_seq_len", 256), pipe.scheduler.config.get("max_image_seq_len", 4096),
    pipe.scheduler.config.get("base_shift", 0.5), pipe.scheduler.config.get("max_shift", 1.15))
sigmas = np.linspace(1.0, 1/N_STEPS, N_STEPS)
timesteps, n = retrieve_timesteps(pipe.scheduler, N_STEPS, device, sigmas=sigmas, mu=mu)
pipe.scheduler.set_begin_index(0)

image_latents = image_latents.clone().requires_grad_(True)   # <- the variable we differentiate
latents = latents.clone()  # noise init, no grad needed on this leaf itself

import torch.utils.checkpoint as ckpt

# STATELESS step: replicate FlowMatchEulerDiscreteScheduler.step()'s math (prev = sample + dt*v)
# WITHOUT calling scheduler.step() itself, whose internal self._step_index counter breaks
# under gradient-checkpoint recomputation (recompute during backward would advance it twice).
sigmas_arr = pipe.scheduler.sigmas.to(device)  # length N_STEPS+1, sigmas_arr[i]/[i+1] match timesteps[i]

def one_step(latents, image_latents, t_scalar, dt_scalar):
    latent_model_input = torch.cat([latents, image_latents], dim=1)
    timestep = t_scalar.expand(latents.shape[0]).to(latents.dtype)
    noise_pred = pipe.transformer(
        hidden_states=latent_model_input, timestep=timestep/1000, guidance=None,
        encoder_hidden_states_mask=prompt_embeds_mask, encoder_hidden_states=prompt_embeds,
        img_shapes=img_shapes, attention_kwargs={}, return_dict=False)[0][:, :latents.size(1)]
    neg_noise_pred = pipe.transformer(
        hidden_states=latent_model_input, timestep=timestep/1000, guidance=None,
        encoder_hidden_states_mask=neg_prompt_embeds_mask, encoder_hidden_states=neg_prompt_embeds,
        img_shapes=img_shapes, attention_kwargs={}, return_dict=False)[0][:, :latents.size(1)]
    comb = neg_noise_pred + CFG * (noise_pred - neg_noise_pred)
    cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True); noise_norm = torch.norm(comb, dim=-1, keepdim=True)
    noise_pred = comb * (cond_norm / noise_norm)
    sample32 = latents.to(torch.float32)
    prev = sample32 + dt_scalar * noise_pred.to(torch.float32)
    return prev.to(latents.dtype)

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
for i, t in enumerate(timesteps):
    dt_i = (sigmas_arr[i+1] - sigmas_arr[i]).to(torch.float32)
    latents = ckpt.checkpoint(one_step, latents, image_latents, t, dt_i, use_reentrant=False)
    print(f"  step {i+1}/{N_STEPS} done  t={time.time()-t0:.1f}s  alloc={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)

mem(f"after {N_STEPS}-step fwd (latents chain built)")

mem("skip decode (latent-space probe)")
loss = (latents.float()**2).mean()   # dummy scalar, latent-space only
torch.cuda.empty_cache()
loss.backward()
torch.cuda.synchronize()
dt = time.time()-t0
mem("after FULL backward")
print(f"grad on image_latents: {'OK' if image_latents.grad is not None else 'NONE'} | "
      f"absmean={image_latents.grad.abs().mean().item():.3e}" if image_latents.grad is not None else "NO GRAD", flush=True)
print(f"TOTAL fwd+bwd time for {N_STEPS} steps (CFG x2): {dt:.1f}s  ({dt/N_STEPS:.1f}s/step)", flush=True)
print("=== PROBE DONE ===", flush=True)
