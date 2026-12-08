# -*- coding: utf-8 -*-
import os, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont

out_dir = "/tmp/qwen_prompt_suite"

clean_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.png"
if not os.path.exists(clean_path):
    clean_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.jpg"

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

print("="*85)
print("=== COMPLETE PROMPT EVALUATION: QWEN 2509 & QWEN 2511 ===")
print("="*85)
for name, (clean_ism, prot_ism) in results.items():
    cidr = (1.0 - prot_ism / (clean_ism + 1e-7)) * 100.0
    print(f"[{name}]")
    print(f"  * Clean Swap ISM (공격력)   : {clean_ism:.4f}")
    print(f"  * Protected Swap ISM (방어력): {prot_ism:.4f}")
    print(f"  * Defense CIDR             : {cidr:.2f}%\n")

# Render Master Grid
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

# Row 1: Qwen 2509 (Official V4 vs Custom)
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

# Row 2: Qwen 2511 (Official V5 vs Custom)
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
