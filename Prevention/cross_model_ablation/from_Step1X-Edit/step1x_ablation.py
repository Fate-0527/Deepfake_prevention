import sys, torch
sys.path.insert(0, ".")
from inference import ImageGenerator
from PIL import Image
S="/home/deepfake/.cache/huggingface/hub/models--stepfun-ai--Step1X-Edit/snapshots/752c0bc28a43f56249f588432a5964f1878c01ff/"; Q="/home/deepfake/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5/"
R="/data2/deepfake/DeepFake_Prevention/Prevention/"
OUTD=R+"cross_model_ablation/results/"
gen=ImageGenerator(ae_path=S+"vae.safetensors", dit_path=S+"step1x-edit-v1p1-official.safetensors",
                   qwen2vl_model_path=Q, device="cuda", offload=True, version="v1.1")

src=Image.open(R+"qwen_edit_attack/data/source.webp").convert("RGB")
tgt=Image.open(R+"qwen_edit_attack/data/target.jpg").convert("RGB")
tgt_at_src=tgt.resize(src.size)   # target content at source geometry (shape match)
PROMPT="Change the background to a snowy mountain, keep the person the same."

# precompute TARGET substitutes matched to source processing
gen.ae=gen.ae.to("cuda")
def make_ref(pil):
    raw_pil,_=gen.input_process_image(pil, img_size=512)
    raw=gen.load_image(raw_pil).to("cuda")
    with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
        lat=gen.ae.encode(raw*2-1)
    return torch.cat([raw,raw],0), torch.cat([lat,lat],0)   # batch [cond,uncond]
tgt_raw2, tgt_lat2 = make_ref(tgt_at_src)

MODE={"m":"baseline"}
orig_prepare=gen.prepare
def prep(prompt, img, ref_image, ref_image_raw):
    if MODE["m"]=="no_VAE": ref_image=tgt_lat2.to(ref_image.dtype)         # VAE 채널 -> 타겟
    if MODE["m"]=="no_VLM": ref_image_raw=tgt_raw2.to(ref_image_raw.dtype) # VLM 채널 -> 타겟
    return orig_prepare(prompt, img, ref_image, ref_image_raw)
gen.prepare=prep

for m in ["baseline","no_VLM","no_VAE"]:
    MODE["m"]=m
    out=gen.generate_image(PROMPT, negative_prompt="", ref_images=src,
                           num_steps=28, cfg_guidance=6.0, seed=42, size_level=512)
    out[0].save(OUTD+f"step1x_{m}.png"); print("SAVED step1x_"+m, flush=True)
print("DONE")
