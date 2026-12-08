# -*- coding: utf-8 -*-
"""Comprehensive Empirical Evaluation: Qwen 2509 vs Qwen 2511 under their respective HuggingFace Official Prompts vs Scene-tailored Prompt.
Runs on Blackwell GPU 0.
"""
import os, sys, time, torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from diffusers import QwenImageEditPlusPipeline

out_dir = "/tmp/qwen_prompt_suite"
os.makedirs(out_dir, exist_ok=True)

body_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.jpg"
if not os.path.exists(body_path): body_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.png"
body = Image.open(body_path).convert("RGB")

clean_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.png"
if not os.path.exists(clean_path): clean_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.jpg"
head_clean = Image.open(clean_path).convert("RGB")

prot_path = "/tmp/cw_comparison_exp/sources/img00000001_bounded_cw.png"
head_prot = Image.open(prot_path).convert("RGB")

# Prompts definition
PROMPT_2509_V4 = "h34d_sw4p: replace the head of Picture 1 by the head from Picture 2, strictly preserving the identity, facial features (eyes, nose, mouth), and skin texture of Picture 2. ensure the new head mimics the identical expression, angle, and rotation found in Picture 1."
PROMPT_2509_V3 = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2. ensure the head and body have correct anatomical proportions, and blend the skin tones, shadows, and lighting naturally so the final result appears as one coherent, realistic person."
PROMPT_2511_V5 = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, and nose structure of Picture 2. copy the eye direction, head rotation, and micro-expressions from Picture 1. high quality, sharp details, 4k"
PROMPT_CUSTOM  = "Replace the entire person in image 1 with the woman in image 2 — her face, hair, and black dress. Keep image 1's background, lighting, and camera framing. One coherent photorealistic person."

# =========================================================================
# Part 1: Qwen 2509 Evaluation
# =========================================================================
print("\n>>> [1/2] Loading Qwen 2509 Pipeline...", flush=True)
pipe_2509 = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2509", torch_dtype=torch.bfloat16)
pipe_2509.enable_model_cpu_offload()
pipe_2509.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name="bfs_head_v4_qwen_image_edit_2509.safetensors", adapter_name="bfs")
pipe_2509.set_adapters("bfs", 1.0)
pipe_2509.set_progress_bar_config(disable=True)

print("  Generating Qwen 2509 Clean + V4...", flush=True)
pipe_2509(image=[body, head_clean], prompt=PROMPT_2509_V4, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2509_clean_v4.png")

print("  Generating Qwen 2509 Clean + V3...", flush=True)
pipe_2509(image=[body, head_clean], prompt=PROMPT_2509_V3, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2509_clean_v3.png")

print("  Generating Qwen 2509 Clean + Custom...", flush=True)
pipe_2509(image=[body, head_clean], prompt=PROMPT_CUSTOM, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2509_clean_custom.png")

print("  Generating Qwen 2509 Protected + V4...", flush=True)
pipe_2509(image=[body, head_prot], prompt=PROMPT_2509_V4, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2509_prot_v4.png")

print("  Generating Qwen 2509 Protected + V3...", flush=True)
pipe_2509(image=[body, head_prot], prompt=PROMPT_2509_V3, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2509_prot_v3.png")

print("  Generating Qwen 2509 Protected + Custom...", flush=True)
pipe_2509(image=[body, head_prot], prompt=PROMPT_CUSTOM, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2509_prot_custom.png")

del pipe_2509
torch.cuda.empty_cache()

# =========================================================================
# Part 2: Qwen 2511 Evaluation
# =========================================================================
print("\n>>> [2/2] Loading Qwen 2511 Pipeline...", flush=True)
pipe_2511 = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
pipe_2511.enable_model_cpu_offload()
pipe_2511.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe_2511.set_adapters("bfs", 1.0)
pipe_2511.set_progress_bar_config(disable=True)

print("  Generating Qwen 2511 Clean + V5...", flush=True)
pipe_2511(image=[body, head_clean], prompt=PROMPT_2511_V5, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2511_clean_v5.png")

print("  Generating Qwen 2511 Clean + Custom...", flush=True)
pipe_2511(image=[body, head_clean], prompt=PROMPT_CUSTOM, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2511_clean_custom.png")

print("  Generating Qwen 2511 Protected + V5...", flush=True)
pipe_2511(image=[body, head_prot], prompt=PROMPT_2511_V5, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2511_prot_v5.png")

print("  Generating Qwen 2511 Protected + Custom...", flush=True)
pipe_2511(image=[body, head_prot], prompt=PROMPT_CUSTOM, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/qwen2511_prot_custom.png")

del pipe_2511
torch.cuda.empty_cache()

# =========================================================================
# Part 3: Calculate ArcFace ISM & CIDR
# =========================================================================
print("\n>>> Calculating ArcFace ISM across all variations...", flush=True)
sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
import insightface
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="antelopev2", root="/home/deepfake/Proactive_Defense/InstantID-faceswap", providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

def get_emb(img_p):
    if not os.path.exists(img_p): return None
    img = np.array(Image.open(img_p).convert("RGB"))[:, :, ::-1]
    faces = app.get(img)
    if len(faces) > 0: return faces[0].embedding
    return None

src_emb = get_emb(clean_path)

def cos_sim(e1, e2):
    if e1 is None or e2 is None: return 0.0
    return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

results = {
    "Qwen 2509 - Official V4 (h34d_sw4p)": (
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2509_clean_v4.png")),
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2509_prot_v4.png"))
    ),
    "Qwen 2509 - Official V3 (head_swap)": (
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2509_clean_v3.png")),
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2509_prot_v3.png"))
    ),
    "Qwen 2509 - Scene-Tailored Prompt": (
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2509_clean_custom.png")),
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2509_prot_custom.png"))
    ),
    "Qwen 2511 - Official V5 (head_swap)": (
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2511_clean_v5.png")),
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2511_prot_v5.png"))
    ),
    "Qwen 2511 - Scene-Tailored Prompt": (
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2511_clean_custom.png")),
        cos_sim(src_emb, get_emb(f"{out_dir}/qwen2511_prot_custom.png"))
    ),
}

print("\n" + "="*85)
print("=== COMPLETE PROMPT EVALUATION: QWEN 2509 & QWEN 2511 ===")
print("="*85)
for name, (clean_ism, prot_ism) in results.items():
    cidr = (1.0 - prot_ism / (clean_ism + 1e-7)) * 100.0
    print(f"[{name}]")
    print(f"  * Clean Swap ISM (공격력)   : {clean_ism:.4f}")
    print(f"  * Protected Swap ISM (방어력): {prot_ism:.4f}")
    print(f"  * Defense CIDR             : {cidr:.2f}%\n")

# =========================================================================
# Part 4: Render Master Grid
# =========================================================================
grid_w, grid_h = 240, 240
cols = 5
rows = 2
margin_left = 180
header_top = 60

canvas = Image.new("RGB", (margin_left + cols * grid_w + 30, header_top + rows * grid_h + 30), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
except:
    font = font_small = ImageFont.load_default()

headers = [
    "Clean Source",
    "Clean Swap (Official)",
    "Protected Swap (Official)",
    "Clean Swap (Tailored)",
    "Protected Swap (Tailored)"
]

for c_idx, title in enumerate(headers):
    x_pos = margin_left + c_idx * grid_w
    draw.rectangle([x_pos + 2, 10, x_pos + grid_w - 4, 50], fill=(240, 244, 250), outline=(200, 210, 225), width=2)
    bbox = draw.textbbox((0, 0), title, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x_pos + (grid_w - tw)//2, 10 + (40 - th)//2), title, fill=(20, 35, 60), font=font)

# Row 1: Qwen 2509
row_y = header_top
draw.rectangle([10, row_y + 2, margin_left - 10, row_y + grid_h - 4], fill=(245, 248, 255), outline=(200, 210, 225), width=2)
draw.text((20, row_y + 90), "Qwen 2509", fill=(20, 35, 60), font=font)
draw.text((20, row_y + 115), "LoRA Head V4", fill=(100, 110, 130), font=font_small)

imgs_2509 = [
    Image.open(clean_path).convert("RGB"),
    Image.open(f"{out_dir}/qwen2509_clean_v4.png").convert("RGB"),
    Image.open(f"{out_dir}/qwen2509_prot_v4.png").convert("RGB"),
    Image.open(f"{out_dir}/qwen2509_clean_custom.png").convert("RGB"),
    Image.open(f"{out_dir}/qwen2509_prot_custom.png").convert("RGB"),
]
for c_idx, im in enumerate(imgs_2509):
    x_pos = margin_left + c_idx * grid_w
    canvas.paste(im.resize((grid_w - 6, grid_h - 6)), (x_pos + 3, row_y + 3))
    draw.rectangle([x_pos + 2, row_y + 2, x_pos + grid_w - 4, row_y + grid_h - 4], outline=(200, 205, 215), width=1)

# Row 2: Qwen 2511
row_y = header_top + grid_h
draw.rectangle([10, row_y + 2, margin_left - 10, row_y + grid_h - 4], fill=(245, 248, 255), outline=(200, 210, 225), width=2)
draw.text((20, row_y + 90), "Qwen 2511", fill=(20, 35, 60), font=font)
draw.text((20, row_y + 115), "LoRA Head V5", fill=(100, 110, 130), font=font_small)

imgs_2511 = [
    Image.open(clean_path).convert("RGB"),
    Image.open(f"{out_dir}/qwen2511_clean_v5.png").convert("RGB"),
    Image.open(f"{out_dir}/qwen2511_prot_v5.png").convert("RGB"),
    Image.open(f"{out_dir}/qwen2511_clean_custom.png").convert("RGB"),
    Image.open(f"{out_dir}/qwen2511_prot_custom.png").convert("RGB"),
]
for c_idx, im in enumerate(imgs_2511):
    x_pos = margin_left + c_idx * grid_w
    canvas.paste(im.resize((grid_w - 6, grid_h - 6)), (x_pos + 3, row_y + 3))
    draw.rectangle([x_pos + 2, row_y + 2, x_pos + grid_w - 4, row_y + grid_h - 4], outline=(200, 205, 215), width=1)

grid_save_path = f"{out_dir}/qwen_2509_2511_prompt_comparison_grid.png"
canvas.save(grid_save_path)
print(f"Master visual grid saved to: {grid_save_path}", flush=True)
print("=== EXPERIMENT COMPLETED SUCCESSFULLY ===", flush=True)
