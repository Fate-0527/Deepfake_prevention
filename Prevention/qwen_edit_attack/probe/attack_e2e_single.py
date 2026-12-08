import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
# -*- coding: utf-8 -*-
"""End-to-end (post-denoising) PGD attack on ONE source, for a fast diagnostic comparison
against the encoder-only surrogate. Backprops through a REDUCED N-step denoising trajectory
(no CFG, for speed) all the way to the source pixels, using the loss:
    loss_id = cos(mean_pool(z_final[output_mask]), mean_pool(z_src[source_mask]))
i.e. does the FINAL (post-denoising) face region still resemble the source's own face-region
latent, mean-pooled to sidestep the source-vs-output coordinate-grid mismatch.
Run: CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     SRC=00196 N_STEPS=8 OPT_STEPS=50 EPS_255=24 python probe/attack_e2e_single.py
"""
import os, gc, time, json
import numpy as np
import torch
import torch.utils.checkpoint as ckpt
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    calculate_dimensions, calculate_shift, retrieve_timesteps, CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE)

DEV = "cuda:0"; torch.cuda.set_device(0); torch.cuda.init()
BASE = "Qwen/Qwen-Image-Edit-2511"
SRC = os.environ.get("SRC", "00196")
N_STEPS = int(os.environ.get("N_STEPS", "8"))
OPT_STEPS = int(os.environ.get("OPT_STEPS", "50"))
EPS = float(os.environ.get("EPS_255", "24")) / 255.
C = float(os.environ.get("C", "50.0"))
LR = float(os.environ.get("LR", "0.02"))
HERE = "celeba_study/"
PROMPT = ("Replace the entire person in image 1 with the woman in image 2 — her face, hair, "
          "and black dress. Keep image 1's background, lighting, and camera framing. "
          "One coherent photorealistic person.")

def mem(tag):
    print(f"[mem] {tag:<28} alloc={torch.cuda.memory_allocated()/1e9:5.1f}GB peak={torch.cuda.max_memory_allocated()/1e9:5.1f}GB", flush=True)

print(f"=== E2E attack SRC={SRC} N_STEPS={N_STEPS} OPT_STEPS={OPT_STEPS} EPS={EPS*255:.0f}/255 C={C} ===", flush=True)
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
for m in [pipe.transformer, pipe.vae, pipe.text_encoder]:
    m.requires_grad_(False)
pipe.transformer.enable_gradient_checkpointing()
device = torch.device(DEV)

body = Image.open("data/target.jpg").convert("RGB")
head = Image.open(os.path.join(HERE, "sources_ffhq", f"{SRC}.png")).convert("RGB")

# ---- VLM: cond-only prompt_embeds (no CFG), detach, offload ----
pipe.text_encoder.to(device)
cond_images = [pipe.image_processor.resize(im, *calculate_dimensions(CONDITION_IMAGE_SIZE, im.size[0]/im.size[1])[::-1]) for im in [body, head]]
with torch.no_grad():
    prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
        image=cond_images, prompt=PROMPT, device=device, num_images_per_prompt=1, max_sequence_length=512)
prompt_embeds = prompt_embeds.detach()
prompt_embeds_mask = prompt_embeds_mask.detach() if prompt_embeds_mask is not None else None
mem("after VLM")
pipe.text_encoder.to("cpu"); gc.collect(); torch.cuda.empty_cache()

# ---- VAE resident (need it live: body encode once, head encode every opt step) ----
pipe.vae.to(device)
bw, bh = calculate_dimensions(VAE_IMAGE_SIZE, body.size[0]/body.size[1])
vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, head.size[0]/head.size[1])
bw, bh, vw, vh = bw//16*16, bh//16*16, vw//16*16, vh//16*16
OPT_RES = int(os.environ.get("OPT_RES", "0"))
if OPT_RES:
    # scale everything down proportionally for the grad-tracked-VAE memory budget;
    # DIAGNOSTIC ONLY -- final verification always uses a real native-res swap.
    sb = OPT_RES / max(bw, bh); sv = OPT_RES / max(vw, vh)
    bw, bh = int(bw*sb)//16*16, int(bh*sb)//16*16
    vw, vh = int(vw*sv)//16*16, int(vh*sv)//16*16
H, W = vw, vh   # output canvas = image[-1] = head's own size (verified empirically)
ncl = pipe.transformer.config.in_channels // 4

body_px = pipe.image_processor.preprocess(body, bh, bw).unsqueeze(2).to(device, torch.bfloat16)
x01 = torch.from_numpy(np.array(head.resize((vw, vh))).astype("float32")/255.).permute(2,0,1)[None].to(device)  # [0,1]

with torch.no_grad():
    latents_init, body_lat = pipe.prepare_latents([body_px], 1, ncl, H, W, prompt_embeds.dtype, device, torch.manual_seed(0), None)
mem("after body VAE encode")

# reference: source's OWN face-region latent (mean-pooled), from the existing arcface mask
src_mask_npz = np.load(os.path.join(HERE, "masks_ffhq", f"{SRC}.npz"))
src_mask_np = src_mask_npz["arcface"]
src_target_Lh, src_target_Lw = vh//8, vw//8
if src_mask_np.shape != (src_target_Lh, src_target_Lw):
    src_mask_np = np.array(Image.fromarray(src_mask_np).resize((src_target_Lw, src_target_Lh), Image.NEAREST))
src_mask = torch.from_numpy(src_mask_np).to(device)
with torch.no_grad():
    z_src_full = pipe.vae.encode((x01.to(torch.bfloat16)*2-1).unsqueeze(2)).latent_dist.mode()  # (1,C,1,h,w)
    z_src_face = z_src_full[:,:,0].permute(0,2,3,1)[:, src_mask]   # (1, Ncells, C)
    phi_src = z_src_face[0].float().mean(dim=0); phi_src = phi_src / phi_src.norm()  # (C,)
print(f"source face cells={int(src_mask.sum())}  phi_src dim={phi_src.shape}", flush=True)

out_mask_npz = np.load("data/output_mask_arcface.npz")
out_mask_np = out_mask_npz["mask"]
target_Lh, target_Lw = vh//8, vw//8
if out_mask_np.shape != (target_Lh, target_Lw):
    out_mask_np = np.array(Image.fromarray(out_mask_np).resize((target_Lw, target_Lh), Image.NEAREST))
out_mask = torch.from_numpy(out_mask_np).to(device)
print(f"output face cells={int(out_mask.sum())}  output canvas {vw}x{vh} (mask rescaled from {out_mask_npz['vw']}x{out_mask_npz['vh']})", flush=True)

img_shapes = [[
    (1, H // pipe.vae_scale_factor // 2, W // pipe.vae_scale_factor // 2),
    (1, bh // pipe.vae_scale_factor // 2, bw // pipe.vae_scale_factor // 2),
    (1, vh // pipe.vae_scale_factor // 2, vw // pipe.vae_scale_factor // 2),
]]

sigmas = np.linspace(1.0, 1/N_STEPS, N_STEPS)
image_seq_len = latents_init.shape[1]
mu = calculate_shift(image_seq_len,
    pipe.scheduler.config.get("base_image_seq_len", 256), pipe.scheduler.config.get("max_image_seq_len", 4096),
    pipe.scheduler.config.get("base_shift", 0.5), pipe.scheduler.config.get("max_shift", 1.15))
timesteps, n = retrieve_timesteps(pipe.scheduler, N_STEPS, device, sigmas=sigmas, mu=mu)
sigmas_arr = pipe.scheduler.sigmas.to(device)
pipe.scheduler.set_begin_index(0)

pipe.transformer.to(device)
mem("after transformer load")

def one_step(latents, image_latents, t_scalar, dt_scalar):
    latent_model_input = torch.cat([latents, image_latents], dim=1)
    timestep = t_scalar.expand(latents.shape[0]).to(latents.dtype)
    noise_pred = pipe.transformer(
        hidden_states=latent_model_input, timestep=timestep/1000, guidance=None,
        encoder_hidden_states_mask=prompt_embeds_mask, encoder_hidden_states=prompt_embeds,
        img_shapes=img_shapes, attention_kwargs={}, return_dict=False)[0][:, :latents.size(1)]
    sample32 = latents.to(torch.float32)
    prev = sample32 + dt_scalar * noise_pred.to(torch.float32)
    return prev.to(latents.dtype)

def face_lat_final(latents_final):
    # latents_final: packed (1, seq, ncl*4) for the OUTPUT canvas -> unpack to (1,ncl,1,H',W')
    unpacked = pipe._unpack_latents(latents_final, H, W, pipe.vae_scale_factor)  # (1,ncl,1,h,w)
    grid = unpacked[:,:,0].permute(0,2,3,1)   # (1,h,w,ncl)
    face = grid[:, out_mask]                   # (1, Ncells, ncl)
    v = face[0].float().mean(dim=0)              # (ncl,)
    return v / v.norm()

w = (torch.randn_like(x01)*0.5).requires_grad_(True)
opt = torch.optim.Adam([w], lr=LR)
best = {"cos": 9.0, "x": None}
t0 = time.time()
for step in range(OPT_STEPS):
    opt.zero_grad(set_to_none=True)
    delta = EPS*torch.tanh(w)
    x_adv = (x01+delta).clamp(0,1)
    head_bf16 = (x_adv.to(torch.bfloat16)*2-1).unsqueeze(2)
    torch.cuda.empty_cache()
    head_lat = pipe._encode_vae_image(image=head_bf16, generator=torch.manual_seed(0))
    head_lat_packed = pipe._pack_latents(head_lat, 1, ncl, head_lat.shape[3], head_lat.shape[4])
    image_latents = torch.cat([body_lat, head_lat_packed], dim=1)

    latents = latents_init.clone()
    for i, t in enumerate(timesteps):
        dt_i = (sigmas_arr[i+1]-sigmas_arr[i]).to(torch.float32)
        latents = ckpt.checkpoint(one_step, latents, image_latents, t, dt_i, use_reentrant=False)

    phi_out = face_lat_final(latents)
    cos = (phi_out*phi_src).sum()
    l2 = delta.flatten().norm(p=2)
    loss = C*cos + l2
    loss.backward()
    opt.step()
    with torch.no_grad():
        cv = cos.item()
        if cv < best["cos"]: best.update(cos=cv, x=x_adv.detach().clone())
    print(f"  opt {step+1}/{OPT_STEPS}  cos={cv:+.4f}  l2={l2.item():.1f}  "
          f"t={time.time()-t0:.0f}s  alloc={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)

xb = best["x"][0].permute(1,2,0).clamp(0,1).float().cpu().numpy()
out_dir = os.path.join(HERE, "protected_e2e"); os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, f"{SRC}_e2e.png")
Image.fromarray((xb*255).round().astype("uint8")).save(out_path)
rec = dict(src=SRC, method="e2e", n_steps=N_STEPS, opt_steps=OPT_STEPS, eps255=EPS*255, c=C, best_cos=best["cos"], secs=round(time.time()-t0))
print(json.dumps(rec)); print("saved", out_path, flush=True)
json.dump(rec, open(os.path.join(out_dir, f"{SRC}_e2e.json"), "w"), indent=1)
