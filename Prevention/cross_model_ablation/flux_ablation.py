import torch
from diffusers import FluxKontextPipeline
from PIL import Image
R="/data2/deepfake/DeepFake_Prevention/Prevention/"
OUTD=R+"cross_model_ablation/results/"
pipe=FluxKontextPipeline.from_pretrained("black-forest-labs/FLUX.1-Kontext-dev", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
src=Image.open(R+"qwen_edit_attack/data/source.webp").convert("RGB")
tgt=Image.open(R+"qwen_edit_attack/data/target.jpg").convert("RGB").resize(src.size)  # target at source size
PROMPT="Change the background to a snowy mountain, keep the person the same."
for tag, img in [("baseline", src), ("no_VAE", tgt)]:   # decoupled: image goes only to VAE
    out=pipe(image=img, prompt=PROMPT, guidance_scale=2.5,
             generator=torch.Generator("cpu").manual_seed(0)).images[0]
    out.save(OUTD+f"flux_{tag}.png"); print("SAVED flux_"+tag, flush=True)
print("DONE")
