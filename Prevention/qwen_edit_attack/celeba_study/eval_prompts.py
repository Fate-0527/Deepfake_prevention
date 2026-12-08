# -*- coding: utf-8 -*-
import os, sys, traceback, torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

DEV = "cuda:0"
print("Loading Qwen 2511...", flush=True)
pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16).to(DEV)
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap", weight_name="bfs_head_v5_2511_original.safetensors", adapter_name="bfs")
pipe.set_adapters("bfs", 1.0)
pipe.set_progress_bar_config(disable=True)

body_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.jpg"
if not os.path.exists(body_path): body_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/target.png"
body = Image.open(body_path).convert("RGB")

clean_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.png"
if not os.path.exists(clean_path): clean_path = "/home/deepfake/Proactive_Defense/qwen_edit_attack/data/sources_celebahq/img00000001.jpg"
head_clean = Image.open(clean_path).convert("RGB")

prot_path = "/tmp/cw_comparison_exp/sources/img00000001_bounded_cw.png"
head_prot = Image.open(prot_path).convert("RGB")

prompt_hf = "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, and nose structure of Picture 2. copy the eye direction, head rotation, and micro-expressions from Picture 1. high quality, sharp details, 4k"

prompt_custom = "Replace the entire person in image 1 with the woman in image 2 — her face, hair, and black dress. Keep image 1's background, lighting, and camera framing. One coherent photorealistic person."

out_dir = "/tmp/prompt_eval"
os.makedirs(out_dir, exist_ok=True)

if not os.path.exists(f"{out_dir}/clean_hf.png"):
    print("1. Generating Clean + HF Prompt...", flush=True)
    pipe(image=[body, head_clean], prompt=prompt_hf, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/clean_hf.png")

if not os.path.exists(f"{out_dir}/clean_custom.png"):
    print("2. Generating Clean + Custom Prompt...", flush=True)
    pipe(image=[body, head_clean], prompt=prompt_custom, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/clean_custom.png")

if not os.path.exists(f"{out_dir}/prot_hf.png"):
    print("3. Generating Protected + HF Prompt...", flush=True)
    pipe(image=[body, head_prot], prompt=prompt_hf, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/prot_hf.png")

if not os.path.exists(f"{out_dir}/prot_custom.png"):
    print("4. Generating Protected + Custom Prompt...", flush=True)
    pipe(image=[body, head_prot], prompt=prompt_custom, true_cfg_scale=4.0, num_inference_steps=20, generator=torch.manual_seed(0)).images[0].save(f"{out_dir}/prot_custom.png")

print("Finished swap generation, measuring ArcFace ISM...", flush=True)
sys.path.insert(0, "/home/deepfake/Proactive_Defense/InstantID-faceswap")
import insightface
from insightface.app import FaceAnalysis
import numpy as np

app = FaceAnalysis(name="antelopev2", root="/home/deepfake/Proactive_Defense/InstantID-faceswap", providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

def get_emb(img_p):
    img = np.array(Image.open(img_p).convert("RGB"))[:, :, ::-1]
    faces = app.get(img)
    if len(faces) > 0:
        return faces[0].embedding
    return None

src_emb = get_emb(clean_path)

def cos_sim(e1, e2):
    if e1 is None or e2 is None: return 0.0
    return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

ism_clean_hf = cos_sim(src_emb, get_emb(f"{out_dir}/clean_hf.png"))
ism_clean_custom = cos_sim(src_emb, get_emb(f"{out_dir}/clean_custom.png"))
ism_prot_hf = cos_sim(src_emb, get_emb(f"{out_dir}/prot_hf.png"))
ism_prot_custom = cos_sim(src_emb, get_emb(f"{out_dir}/prot_custom.png"))

print("\n" + "="*70)
print("=== PROMPT COMPARISON NUMERICAL EVALUATION (Qwen 2511) ===")
print("="*70)
print(f"[Clean Source Swap ISM (높을수록 합성 성공)]")
print(f"  * HF Recommended Prompt : ISM = {ism_clean_hf:.4f}")
print(f"  * Scene-Tailored Prompt  : ISM = {ism_clean_custom:.4f}")
print(f"\n[Protected Source Swap ISM (낮을수록 방어 성공)]")
print(f"  * HF Recommended Prompt : ISM = {ism_prot_hf:.4f} (CIDR = {1.0 - ism_prot_hf/(ism_clean_hf+1e-7):.4f})")
print(f"  * Scene-Tailored Prompt  : ISM = {ism_prot_custom:.4f} (CIDR = {1.0 - ism_prot_custom/(ism_clean_custom+1e-7):.4f})")
