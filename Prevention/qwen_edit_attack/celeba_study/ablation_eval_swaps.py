# -*- coding: utf-8 -*-
"""Step 2: Run SimSwap and InstantID swappers on ablation generated images and compute final ISM table.
Uses instantid_faceswap python environment.
"""
import os, sys, glob, json, math, numpy as np, torch, cv2
from PIL import Image

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
INSTANTID_DIR = f"{BASE_DIR}/Instant/InstantID-faceswap"

sys.path.insert(0, INSTANTID_DIR)
sys.path.insert(0, f"{BASE_DIR}/swap_runners")

from insightface.app import FaceAnalysis
app = FaceAnalysis(name='antelopev2', root=f'{INSTANTID_DIR}', providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))
app.det_model.det_thresh = 0.05

def get_emb(p_or_img):
    if isinstance(p_or_img, str):
        im = cv2.imread(p_or_img)
    else:
        im = cv2.cvtColor(np.array(p_or_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    if im is None: return None
    f = app.get(im)
    if not f: return None
    return sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']

def cos_sim(a, b):
    if a is None or b is None: return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

meta_path = "/tmp/ablation_rs/meta.json"
if not os.path.exists(meta_path):
    print("Error: /tmp/ablation_rs/meta.json not found yet.")
    sys.exit(1)

with open(meta_path) as f:
    meta = json.load(f)

# Load SimSwap model
DFRAP = f"{BASE_DIR}/DF_RAP"
os.chdir(DFRAP); sys.path.insert(0, DFRAP); sys.path.insert(0, f"{DFRAP}/SimSwap")
sys.argv = ['x', '--isTrain', 'false', '--name', 'people', '--which_epoch', 'latest', '--crop_size', '224',
            '--Arc_path', 'SimSwap/arcface_model/arcface_checkpoint.tar',
            '--pic_a_path', 'x', '--pic_b_path', 'x', '--no_simswaplogo']
from torchvision import transforms
from utils.utils import Image2tensor, denorm
from SimSwap.options.test_options import TestOptions
from deepfakes import simswap_model, simswap_fake
from torchvision.utils import save_image

opt = TestOptions().parse(); simG = simswap_model(opt)
target_path = f"{CS_DIR}/sources_celebahq/img00000005.png"
if not os.path.exists(target_path):
    target_path = f"{CS_DIR}/sources_celebahq/img00000005.jpg"

tf = transforms.Compose([transforms.ToTensor(), transforms.Resize([256, 256])])
img_att = tf(Image.open(target_path).convert('RGB'))[None].cuda()

def run_simswap(src_p, out_p):
    save_image(denorm(simswap_fake(img_att, Image2tensor(src_p).cuda(), simG)), out_p)
    return out_p

# Load InstantID Pipeline
os.chdir(INSTANTID_DIR)
from diffusers.utils import load_image
from diffusers.models import ControlNetModel
from diffusers import LCMScheduler
from pipeline_stable_diffusion_xl_instantid_inpaint import StableDiffusionXLInstantIDInpaintPipeline
from faceswap import resize_img, prepareMaskAndPoseAndControlImage

controlnet = ControlNetModel.from_pretrained(f"{INSTANTID_DIR}/checkpoints/ControlNetModel", torch_dtype=torch.float16, use_safetensors=True)
pipe = StableDiffusionXLInstantIDInpaintPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0', controlnet=controlnet, torch_dtype=torch.float16)
pipe.cuda(); pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_ip_adapter_instantid(f"{INSTANTID_DIR}/checkpoints/ip-adapter.bin")
pipe.load_lora_weights(f"{INSTANTID_DIR}/checkpoints/pytorch_lora_weights.safetensors")
pipe.fuse_lora()

pose_image = load_image(target_path)
pfi = app.get(cv2.cvtColor(np.array(pose_image.convert("RGB")), cv2.COLOR_RGB2BGR))
pfi = sorted(pfi, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
images, position = prepareMaskAndPoseAndControlImage(pose_image, pfi, 60, 40, True)
mask_ii, pose_pp, control_image = images
NEG = '(lowres, low quality, worst quality:1.2), (text:1.2), watermark, deformed, ugly, disfigured'

def run_instantid(src_p, out_p):
    emb = get_emb(src_p)
    if emb is None: return False
    res_img = pipe(prompt='', negative_prompt=NEG, image_embeds=emb, control_image=control_image, image=pose_pp,
                   mask_image=mask_ii, controlnet_conditioning_scale=0.8, strength=0.7, ip_adapter_scale=0.3,
                   num_inference_steps=int(math.ceil(3/0.7)), guidance_scale=0.0).images[0]
    x, y, w, h = position; pose2 = pose_image.copy(); pose2.paste(res_img.resize((w,h)), (x,y)); pose2.save(out_p)
    return True

swap_out_dir = "/tmp/ablation_rs/swaps"
os.makedirs(swap_out_dir, exist_ok=True)

# Evaluate Condition A (OFF) and Condition B (ON)
for cond in ["off", "on"]:
    print(f"=== Evaluating Swappers for Condition {cond.upper()} ===", flush=True)
    for rec in meta[cond]:
        sid = rec["sid"]
        clean_src = f"{CS_DIR}/sources_celebahq/{sid}.png"
        if not os.path.exists(clean_src): clean_src = f"{CS_DIR}/sources_celebahq/{sid}.jpg"
        clean_emb = get_emb(clean_src)

        prot_src = f"/tmp/ablation_rs/{cond}/{sid}.png"
        
        # SimSwap
        ss_out = f"{swap_out_dir}/{cond}_{sid}_simswap.png"
        run_simswap(prot_src, ss_out)
        rec["ism_simswap"] = cos_sim(clean_emb, get_emb(ss_out))

        # InstantID
        iid_out = f"{swap_out_dir}/{cond}_{sid}_iid.png"
        ok = run_instantid(prot_src, iid_out)
        rec["ism_instantid"] = cos_sim(clean_emb, get_emb(iid_out)) if ok else None

        print(f"[{cond.upper()}] {sid} -> SimSwap ISM: {rec['ism_simswap']:.4f} | InstantID ISM: {rec['ism_instantid']}", flush=True)

def summarize(rec_list):
    gn = float(np.mean([r["step1_grad_norm"] for r in rec_list]))
    sa = float(np.mean([r["s_arc_eot"] for r in rec_list]))
    reach = float(np.mean([1.0 if r["success"] else 0.0 for r in rec_list])) * 100.0
    psnr = float(np.mean([r["psnr"] for r in rec_list]))
    ssim = float(np.mean([r["ssim"] for r in rec_list]))
    sim_ism = float(np.mean([r["ism_simswap"] for r in rec_list if r.get("ism_simswap") is not None]))
    iid_ism = float(np.mean([r["ism_instantid"] for r in rec_list if r.get("ism_instantid") is not None]))
    return {
        "grad_norm": gn,
        "s_arc": sa,
        "reachability": reach,
        "psnr": psnr,
        "ssim": ssim,
        "sim_ism": sim_ism,
        "iid_ism": iid_ism
    }

sum_A = summarize(meta["off"])
sum_B = summarize(meta["on"])

table_md = f"""# C&W Optimization Random Start ON/OFF Ablation Study Results

| Condition | Step 1 Grad Norm (mean) | Final s_arc_eot (mean) | Target Tau Reachability (%) | Protection PSNR (dB) | Protection SSIM | Final Swapped ISM - SimSwap (mean) | Final Swapped ISM - InstantID (mean) |
|---|---|---|---|---|---|---|---|
| **Condition A (OFF / Pure C&W)** | {sum_A['grad_norm']:.4f} | {sum_A['s_arc']:.4f} | {sum_A['reachability']:.1f}% | {sum_A['psnr']:.2f} | {sum_A['ssim']:.4f} | {sum_A['sim_ism']:.4f} | {sum_A['iid_ism']:.4f} |
| **Condition B (ON / Ours η=4/255)** | **{sum_B['grad_norm']:.4f}** | **{sum_B['s_arc']:.4f}** | **{sum_B['reachability']:.1f}%** | **{sum_B['psnr']:.2f}** | **{sum_B['ssim']:.4f}** | **{sum_B['sim_ism']:.4f}** | **{sum_B['iid_ism']:.4f}** |
"""

print("\n" + "="*90)
print(table_md)
print("="*90)

out_md_path = f"{CS_DIR}/results/ablation_random_start_results.md"
os.makedirs(f"{CS_DIR}/results", exist_ok=True)
with open(out_md_path, "w") as f:
    f.write(table_md)

print(f"Results successfully saved to {out_md_path}")
