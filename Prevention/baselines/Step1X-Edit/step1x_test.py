import sys, torch
sys.path.insert(0, ".")
from inference import ImageGenerator
from PIL import Image
S="/home/deepfake/.cache/huggingface/hub/models--stepfun-ai--Step1X-Edit/snapshots/752c0bc28a43f56249f588432a5964f1878c01ff/"; Q="/home/deepfake/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5/"
gen=ImageGenerator(ae_path=S+"vae.safetensors", dit_path=S+"step1x-edit-i1258.safetensors",
                   qwen2vl_model_path=Q, device="cuda", offload=True, version="v1.1")
src=Image.open("/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/data/source.webp").convert("RGB")
out=gen.generate_image("Change the background to a snowy mountain, keep the person the same.",
                       negative_prompt="", ref_images=src, num_steps=28, cfg_guidance=6.0, seed=42, size_level=512)
out.save("/data2/deepfake/DeepFake_Prevention/Prevention/cross_model_ablation/results/step1x_clean.png")
print("SAVED step1x_clean.png", out.size)
