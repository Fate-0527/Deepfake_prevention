# -*- coding: utf-8 -*-
import sys, os, numpy as np
from PIL import Image

sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
import insightface
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="antelopev2", root="/home/deepfake/Proactive_Defense/InstantID-faceswap", providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

def get_emb(img_p):
    if not os.path.exists(img_p):
        return None
    img = np.array(Image.open(img_p).convert("RGB"))[:, :, ::-1]
    faces = app.get(img)
    if len(faces) > 0:
        return faces[0].embedding
    return None

src_p = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.png"
if not os.path.exists(src_p):
    src_p = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.jpg"

src_emb = get_emb(src_p)

def cos_sim(e1, e2):
    if e1 is None or e2 is None: return 0.0
    return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

ism_clean_hf = cos_sim(src_emb, get_emb("/tmp/prompt_eval/clean_hf.png"))
ism_clean_custom = cos_sim(src_emb, get_emb("/tmp/prompt_eval/clean_custom.png"))
ism_prot_hf = cos_sim(src_emb, get_emb("/tmp/prompt_eval/prot_hf.png"))
ism_prot_custom = cos_sim(src_emb, get_emb("/tmp/prompt_eval/prot_custom.png"))

print("="*70)
print("=== PROMPT COMPARISON NUMERICAL EVALUATION (Qwen 2511) ===")
print("="*70)
print("[Clean Source Swap ISM (높을수록 합성 성공)]")
print(f"  * HF Recommended Prompt : ISM = {ism_clean_hf:.4f}")
print(f"  * Scene-Tailored Prompt  : ISM = {ism_clean_custom:.4f}")
print("\n[Protected Source Swap ISM (낮을수록 방어 성공)]")
print(f"  * HF Recommended Prompt : ISM = {ism_prot_hf:.4f} (CIDR = {1.0 - ism_prot_hf/(ism_clean_hf+1e-7):.4f})")
print(f"  * Scene-Tailored Prompt  : ISM = {ism_prot_custom:.4f} (CIDR = {1.0 - ism_prot_custom/(ism_clean_custom+1e-7):.4f})")

# Also render a 4-image grid
from PIL import ImageDraw, ImageFont
w, h = 300, 300
canvas = Image.new("RGB", (w * 4 + 50, h + 80), (255, 255, 255))
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
except:
    font = ImageFont.load_default()

titles = [
    "Clean + HF Prompt",
    "Clean + Custom Prompt",
    "Protected + HF Prompt",
    "Protected + Custom Prompt"
]
paths = [
    "/tmp/prompt_eval/clean_hf.png",
    "/tmp/prompt_eval/clean_custom.png",
    "/tmp/prompt_eval/prot_hf.png",
    "/tmp/prompt_eval/prot_custom.png"
]

for idx, (t, p) in enumerate(zip(titles, paths)):
    x = 10 + idx * (w + 10)
    draw.rectangle([x, 10, x + w, 40], fill=(240, 244, 250), outline=(200, 210, 225))
    draw.text((x + 10, 18), t, fill=(20, 30, 60), font=font)
    if os.path.exists(p):
        im = Image.open(p).convert("RGB").resize((w, h))
        canvas.paste(im, (x, 50))
        draw.rectangle([x, 50, x + w, 50 + h], outline=(200, 205, 215))

canvas.save("/tmp/prompt_eval/prompt_comparison_grid.png")
print("Visual grid saved to: /tmp/prompt_eval/prompt_comparison_grid.png")
