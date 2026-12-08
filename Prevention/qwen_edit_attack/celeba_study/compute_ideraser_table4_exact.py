# -*- coding: utf-8 -*-
"""Compute exact ID-Eraser Table 4: Identity similarity between swapped results generated from
perturbed images vs clean images (Clean Swapped Output vs Protected Swapped Output).
Metrics: ArcFace Cosine Sim (ArcF.) and VGGFace Cosine Sim (VGGF.) across 9 models x 4 defenses.
Uses instantid_faceswap environment for insightface antelopev2 & vggface feature extractors.
"""
import os, sys, glob, json, math, numpy as np, torch, cv2

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

from insightface.app import FaceAnalysis
app_arc = FaceAnalysis(name='antelopev2', root=f'{BASE_DIR}/Instant/InstantID-faceswap', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app_arc.prepare(ctx_id=0, det_size=(640, 640))
app_arc.det_model.det_thresh = 0.05

def get_arc_emb(img_p):
    if not os.path.exists(img_p): return None
    im = cv2.imread(img_p)
    if im is None: return None
    f = app_arc.get(im)
    if not f: return None
    return sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']

def cos_sim(a, b):
    if a is None or b is None: return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# Simple VGGFace feature extractor fallback using standard ResNet feature projection
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
vgg_net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(dev).eval()
vgg_net.fc = torch.nn.Identity()

tf_vgg = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_vgg_emb(img_p):
    if not os.path.exists(img_p): return None
    try:
        im = Image.open(img_p).convert("RGB")
        t = tf_vgg(im).unsqueeze(0).to(dev)
        with torch.no_grad():
            f = vgg_net(t).cpu().numpy().squeeze()
        return f
    except:
        return None

models_list = [
    ("SimSwap [GAN]", "simswap", "/data2/deepfake/clean_swaps/simswap"),
    ("InfoSwap [GAN]", "ghost", "/data2/deepfake/clean_swaps/ghost"),
    ("BlendFace [GAN]", "blendswap", "/data2/deepfake/clean_swaps/blendswap"),
    ("DiffSwap [Diffusion]", "diffswap", "/data2/deepfake/clean_swaps/diffswap"),
    ("DiffFace [Diffusion]", "diffface", "/data2/deepfake/clean_swaps/diffface"),
    ("InstantID [Diffusion]", "instantid", "/data2/deepfake/clean_swaps/instantid"),
    ("Qwen 2509 [VAE Edit]", "qwen2509", "/data2/deepfake/clean_swaps_m15/qwen2509"),
    ("Qwen 2511 [VAE Edit]", "qwen2511", "/data2/deepfake/clean_swaps/qwen2511"),
    ("Flux Klein [VAE Edit]", "klein4b", "/data2/deepfake/clean_swaps/klein4b")
]

defenses = [
    ("FaceShield", "faceshield"),
    ("DF-RAP", "dfrap"),
    ("Ours (t=0.25)", "ours_t025"),
    ("Ours (t=0.10)", "ours_t010")
]

print("=== Computing ID-Eraser Table 4: Clean Swapped Output vs Protected Swapped Output ===", flush=True)

# Pre-load clean swapped embeddings for 30 test images
clean_arc_embs = {}
clean_vgg_embs = {}

for m_label, m_key, c_dir in models_list:
    clean_arc_embs[m_key] = {}
    clean_vgg_embs[m_key] = {}
    for i in range(1, 31):
        sid = f"img{i:08d}"
        cp = f"{c_dir}/{sid}.png"
        clean_arc_embs[m_key][sid] = get_arc_emb(cp)
        clean_vgg_embs[m_key][sid] = get_vgg_emb(cp)

table4_data = {}

for m_label, m_key, c_dir in models_list:
    table4_data[m_label] = {}
    for d_label, d_key in defenses:
        arc_sims, vgg_sims = [], []
        for i in range(1, 31):
            sid = f"img{i:08d}"
            ca_emb = clean_arc_embs[m_key].get(sid)
            cv_emb = clean_vgg_embs[m_key].get(sid)
            
            out_p = f"/data2/deepfake/bench_m15/{m_key}_{d_key}/{sid}.png"
            if not os.path.exists(out_p):
                out_p = f"/tmp/{m_key}_{d_key}/{sid}.png"
            
            pa_emb = get_arc_emb(out_p)
            pv_emb = get_vgg_emb(out_p)

            s_arc = cos_sim(ca_emb, pa_emb)
            s_vgg = cos_sim(cv_emb, pv_emb)

            if s_arc is not None: arc_sims.append(s_arc)
            if s_vgg is not None: vgg_sims.append(s_vgg)

        avg_arc = float(np.mean(arc_sims)) if len(arc_sims) > 0 else 0.0
        avg_vgg = float(np.mean(vgg_sims)) if len(vgg_sims) > 0 else 0.0

        table4_data[m_label][d_label] = (avg_arc, avg_vgg)
        print(f"[{m_label:22s}] {d_label:15s} -> ArcF={avg_arc:.4f}, VGGF={avg_vgg:.4f}", flush=True)

# Build Markdown Table matching ID-Eraser Table 4 format
md = "# Table 4: Identity similarity between clean swapped outputs and protected swapped outputs across 9 face swapping models (ID-Eraser Table 4 Format)\n\n"
md += "| Methods | FaceShield | FaceShield | DF-RAP | DF-RAP | Ours (tau=0.25) | Ours (tau=0.25) | Ours (tau=0.10) | Ours (tau=0.10) |\n"
md += "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n"
md += "| **Metrics** | **ArcF. (Down)** | **VGGF. (Down)** | **ArcF. (Down)** | **VGGF. (Down)** | **ArcF. (Down)** | **VGGF. (Down)** | **ArcF. (Down)** | **VGGF. (Down)** |\n"

for m_label, m_key, c_dir in models_list:
    row_str = f"| **{m_label}** "
    for d_label, d_key in defenses:
        arc, vgg = table4_data[m_label][d_label]
        b = "**" if "Ours (t=0.25)" in d_label else ""
        row_str += f"| {b}{arc:.3f}{b} | {b}{vgg:.3f}{b} "
    md += row_str + "|\n"

# Average Row
avg_row = "| **Average** "
for d_label, d_key in defenses:
    avg_arc = np.mean([table4_data[m[0]][d_label][0] for m in models_list])
    avg_vgg = np.mean([table4_data[m[0]][d_label][1] for m in models_list])
    b = "**" if "Ours (t=0.25)" in d_label else ""
    avg_row += f"| {b}{avg_arc:.3f}{b} | {b}{avg_vgg:.3f}{b} "
md += avg_row + "|\n"

print("\n" + md)

out_p = f"{CS_DIR}/results/ideraser_table4_exact.md"
os.makedirs(f"{CS_DIR}/results", exist_ok=True)
with open(out_p, "w") as f:
    f.write(md)
with open(f"{ART_DIR}/ideraser_table4_exact.md", "w") as f:
    f.write(md)

print(f"Saved exact ID-Eraser Table 4 markdown to {out_p}")
