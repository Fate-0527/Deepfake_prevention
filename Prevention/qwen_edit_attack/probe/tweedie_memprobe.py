import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
"""
Memory probe: can a SINGLE-step Tweedie backward through Qwen-Image-Edit's 20B
transformer fit on one A6000 (48GB)?

Strategy:
  - Stage modules on GPU one at a time (text_encoder -> VAE -> transformer) so the
    ~40GB transformer weights don't have to share VRAM with the other encoders.
  - Run encode_prompt + VAE encode under no_grad (conditioning prep).
  - Run ONE transformer forward at a single timestep WITH grad + gradient checkpointing,
    compute the flow-matching 1-step (Tweedie) estimate z0_hat = z_t - sigma * v_pred,
    backward a dummy loss, and report peak VRAM.

If this OOMs even at 256px, the output-space (null-edit/Tweedie) attack is infeasible
on this GPU and we fall back to encoder-space attacks.
"""
import os, gc, time
import numpy as np
import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

DEV = "cuda:0"
RES = int(os.environ.get("PROBE_RES", "256"))   # try 256, then 384, then 448
BASE = "Qwen/Qwen-Image-Edit-2511"

torch.cuda.set_device(0)
torch.cuda.init()

def mem(tag):
    a = torch.cuda.memory_allocated() / 1e9
    p = torch.cuda.max_memory_allocated() / 1e9
    print(f"[mem] {tag:<32} alloc={a:6.2f}GB  peak={p:6.2f}GB")

print(f"=== Tweedie 1-step memory probe @ {RES}px ===")
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
# freeze everything (we never update model weights)
for m in [pipe.transformer, pipe.vae, pipe.text_encoder]:
    m.requires_grad_(False)
if hasattr(pipe.transformer, "enable_gradient_checkpointing"):
    pipe.transformer.enable_gradient_checkpointing()
    print("gradient checkpointing: ON")

nparams = sum(p.numel() for p in pipe.transformer.parameters())
print(f"transformer params: {nparams/1e9:.1f}B  (bf16 ~= {nparams*2/1e9:.1f}GB weights)")

# ---- inputs ----
body = Image.open("data/target.jpg").convert("RGB")          # Image1 (kept scene)
head = Image.open("data/protected_source.jpg").convert("RGB") if os.path.exists("data/protected_source.jpg") else Image.open("data/source.webp").convert("RGB")
prompt = "Replace the person in image 1 with the person in image 2. Keep image 1's background."

H = W = RES
device = torch.device(DEV)
pipe._guidance_scale = 1.0
pipe._attention_kwargs = {}

# ---- stage 1: text_encoder on GPU -> prompt_embeds ----
torch.cuda.reset_peak_memory_stats()
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, CONDITION_IMAGE_SIZE
pipe.text_encoder.to(device)
cond_images = []
for img in [body, head]:
    cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, img.size[0] / img.size[1])
    cond_images.append(pipe.image_processor.resize(img, ch, cw))
with torch.no_grad():
    prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
        image=cond_images, prompt=prompt, device=device, num_images_per_prompt=1, max_sequence_length=512)
prompt_embeds = prompt_embeds.detach();
mem("after encode_prompt (VLM)")
pipe.text_encoder.to("cpu"); gc.collect(); torch.cuda.empty_cache()

# ---- stage 2: VAE on GPU -> image_latents + noisy latents ----
pipe.vae.to(device)
vae_images = []
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import VAE_IMAGE_SIZE
vae_sizes = []
for img in [body, head]:
    vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, img.size[0] / img.size[1])
    vae_sizes.append((vw, vh))
    vae_images.append(pipe.image_processor.preprocess(img, vh, vw).unsqueeze(2))
num_channels_latents = pipe.transformer.config.in_channels // 4
with torch.no_grad():
    latents, image_latents = pipe.prepare_latents(
        vae_images, 1, num_channels_latents, H, W, prompt_embeds.dtype, device, torch.manual_seed(0), None)
mem("after VAE encode (image_latents)")
pipe.vae.to("cpu"); gc.collect(); torch.cuda.empty_cache()

img_shapes = [[
    (1, H // pipe.vae_scale_factor // 2, W // pipe.vae_scale_factor // 2),
    *[(1, vh // pipe.vae_scale_factor // 2, vw // pipe.vae_scale_factor // 2) for vw, vh in vae_sizes],
]]

# ---- stage 3: transformer on GPU -> 1-step forward + Tweedie + backward ----
pipe.transformer.to(device)
mem("after transformer load")

# flow-matching sigma for a single mid timestep
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift
image_seq_len = latents.shape[1]
mu = calculate_shift(
    image_seq_len,
    pipe.scheduler.config.get("base_image_seq_len", 256),
    pipe.scheduler.config.get("max_image_seq_len", 4096),
    pipe.scheduler.config.get("base_shift", 0.5),
    pipe.scheduler.config.get("max_shift", 1.15),
)
pipe.scheduler.set_timesteps(20, device=device, mu=mu)
t = pipe.scheduler.timesteps[10]
sigma = (t / 1000).to(prompt_embeds.dtype)

# the source enters via image_latents; mark it as the variable we differentiate
image_latents = image_latents.clone().requires_grad_(True)
latents = latents.clone().requires_grad_(True)
latent_model_input = torch.cat([latents, image_latents], dim=1)
timestep = t.expand(latents.shape[0]).to(latents.dtype)

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
v = pipe.transformer(
    hidden_states=latent_model_input,
    timestep=timestep / 1000,
    guidance=None,
    encoder_hidden_states_mask=prompt_embeds_mask,
    encoder_hidden_states=prompt_embeds,
    img_shapes=img_shapes,
    attention_kwargs={},
    return_dict=False,
)[0]
v = v[:, : latents.size(1)]
z0_hat = latents - sigma * v                    # Tweedie / flow 1-step clean estimate
loss = (z0_hat.float() ** 2).mean()             # dummy scalar
loss.backward()
torch.cuda.synchronize()
dt = time.time() - t0
mem("after 1-step fwd+bwd")
print(f"grad on image_latents: {'OK' if image_latents.grad is not None else 'NONE'} | "
      f"absmean={image_latents.grad.abs().mean().item():.3e}")
print(f"1-step fwd+bwd time: {dt:.1f}s")
print("=== PROBE PASSED: Tweedie 1-step backward fits in memory ===")
