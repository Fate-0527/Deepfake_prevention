# -*- coding: utf-8 -*-
"""Full Ablation Experiment Script for C&W Optimization Random Start ON vs OFF.
Evaluates:
- Step 1 Grad Norm (mean)
- Final s_arc_eot (mean)
- Target Tau Reachability (%)
- Protection PSNR / SSIM (mean)
- Final Swapped ISM - SimSwap / InstantID (mean)
"""
import os, sys, glob, json, time, math, random, numpy as np, torch, torch.nn.functional as F
from PIL import Image

DEV = "cuda:0"
torch.cuda.set_device(0)

BASE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention"
CS_DIR = f"{BASE_DIR}/qwen_edit_attack/celeba_study"
sys.path.append(f"{BASE_DIR}/Instant/InstantID-faceswap")
from differentiable_arcface import DifferentiableArcFace
from diffusers import AutoencoderKLQwenImage

# InsightFace setup for ISM
from insightface.app import FaceAnalysis
app = FaceAnalysis(name='antelopev2', root=f'{BASE_DIR}/InstantID-faceswap', providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))
app.det_model.det_thresh = 0.05

def get_face_emb(img_pil_or_path):
    if isinstance(img_pil_or_path, str):
        im = np.array(Image.open(img_pil_or_path).convert("RGB"))[:, :, ::-1]
    else:
        im = np.array(img_pil_or_path.convert("RGB"))[:, :, ::-1]
    if im is None: return None
    f = app.get(im)
    if not f: return None
    return sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']

def cos_sim(a, b):
    if a is None or b is None: return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# Models for attack
ARC_ONNX = f"{BASE_DIR}/InstantID-faceswap/models/antelopev2/glintr100.onnx"
NETARC   = f"{BASE_DIR}/SimSwap/arcface_model/arcface_checkpoint.tar"

TAU_VAE = 0.10
TAU_ARC = -0.50
KAPPA   = 0.05
LAM_VAE = 0.25
LAM_ARC = 1.0
STEPS   = 400
BSEARCH = 3
C_INIT  = 3e4
LR      = 0.01
ETA     = 4/255
EOT_K   = 4
EOT_MIN = 0.25
JIT     = 1.5

vae = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae",
                                             torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
def venc(t): return vae.encode((t*2-1).unsqueeze(2)).latent_dist.mode()
def grid(z): return z[:, :, 0] if z.dim() == 5 else z

arc = DifferentiableArcFace(ARC_ONNX, DEV)
sys.path.insert(0, f"{BASE_DIR}/SimSwap")
netArc = torch.load(NETARC, map_location=DEV, weights_only=False).eval()
for p in netArc.parameters(): p.requires_grad_(False)
IMN_M = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
IMN_S = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

def align(xp, theta):
    g = F.affine_grid(theta, [xp.shape[0], 3, 112, 112], align_corners=False)
    return F.grid_sample(xp, g, mode="bilinear", padding_mode="border", align_corners=False)

def emb_glint(xp, theta):
    return arc.net(((align(xp, theta) * 255.) / 255. - 0.5) / 0.5).reshape(xp.shape[0], -1)

def emb_net(xp, theta):
    return netArc((align(xp, theta) - IMN_M) / IMN_S).flatten(1)

def eot_resize(xp):
    if EOT_K <= 1: return [xp]
    H, W = xp.shape[-2:]; outs = [xp]
    for _ in range(EOT_K - 1):
        s = random.uniform(EOT_MIN, 1.0); h2 = max(32, int(H*s)); w2 = max(32, int(W*s))
        outs.append(F.interpolate(F.interpolate(xp, size=(h2, w2), mode="bilinear", align_corners=False),
                                  size=(H, W), mode="bilinear", align_corners=False))
    return outs

BACKBONES = [('glint', emb_glint), ('net', emb_net)]

def calc_psnr(img1, img2):
    mse = float(((img1 - img2)**2).mean())
    if mse == 0: return 100.0
    return 20.0 * math.log10(1.0 / math.sqrt(mse))

def calc_ssim_tensor(t1, t2):
    # Simplified SSIM computation on PyTorch Tensors in [0, 1]
    C1 = 0.01 ** 2; C2 = 0.03 ** 2
    mu1 = F.avg_pool2d(t1, 11, stride=1, padding=5)
    mu2 = F.avg_pool2d(t2, 11, stride=1, padding=5)
    mu1_sq = mu1.pow(2); mu2_sq = mu2.pow(2); mu1_mu2 = mu1 * mu2
    sigma1_sq = F.avg_pool2d(t1 * t1, 11, stride=1, padding=5) - mu1_sq
    sigma2_sq = F.avg_pool2d(t2 * t2, 11, stride=1, padding=5) - mu2_sq
    sigma12 = F.avg_pool2d(t1 * t2, 11, stride=1, padding=5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim_map.mean().item())

def run_attack_sample(sid, use_random_start=True):
    src_path = f"{CS_DIR}/src_celebahq/{sid}.png"
    mask_path = f"{CS_DIR}/masks_celebahq/{sid}.npz"
    img = Image.open(src_path).convert("RGB"); W, H = img.size
    img_np = np.array(img, dtype="float32")/255.
    x = torch.from_numpy(img_np).permute(2, 0, 1)[None].to(DEV)
    npz = np.load(mask_path)
    lm = torch.from_numpy(npz["arcface"]).to(DEV); kps = npz["kps"].astype("float32")
    theta0 = arc._theta(kps, W, H)
    thetas = [theta0] + [arc._theta(kps + np.random.randn(*kps.shape).astype("float32")*JIT, W, H)
                         for _ in range(EOT_K - 1)]
    
    with torch.no_grad():
        phi = grid(venc(x)).permute(0, 2, 3, 1)[:, lm].flatten(1)
        e0 = {n: f(x, theta0).detach() for n, f in BACKBONES}

    def s_vae(xp):
        return F.cosine_similarity(grid(venc(xp)).permute(0, 2, 3, 1)[:, lm].flatten(1), phi).mean()

    def s_arc(xp):
        views = eot_resize(xp); tot = 0.; n = 0
        for k, t in enumerate(views):
            th = thetas[k % len(thetas)]
            for name, f in BACKBONES:
                tot = tot + F.cosine_similarity(f(t, th).float(), e0[name].float()).mean(); n += 1
        return tot / max(n, 1)

    best = {"cost": float("inf"), "x": None, "sv": None, "sa": None}
    fb = {"viol": float("inf"), "x": None, "sv": None, "sa": None}
    lo, hi, c = 0.0, float("inf"), C_INIT
    step1_grad_norm = None

    for b in range(BSEARCH):
        if use_random_start:
            # Condition B (Random Start ON / Ours, eta = 4/255)
            noise = torch.empty_like(x).uniform_(-ETA, ETA)
            x_init = torch.clamp(x + noise, 1e-6, 1 - 1e-6)
        else:
            # Condition A (Random Start OFF / Pure C&W)
            x_init = torch.clamp(x.clone(), 1e-6, 1 - 1e-6)

        w = torch.atanh(2 * x_init - 1).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=LR); ok_any = False

        for _st in range(STEPS):
            opt.zero_grad(set_to_none=True)
            xp = 0.5 * (torch.tanh(w) + 1); d = xp - x
            sv = s_vae(xp)
            sa = s_arc(xp)
            cost = (d * d).sum()
            margin = (LAM_VAE * torch.clamp(sv - TAU_VAE, min=-KAPPA)
                      + LAM_ARC * torch.clamp(sa - TAU_ARC, min=-KAPPA))
            total_loss = cost + c * margin
            total_loss.backward()

            if _st == 0 and step1_grad_norm is None:
                step1_grad_norm = float(w.grad.norm().item())

            opt.step()

            with torch.no_grad():
                viol = max(sv.item() - TAU_VAE, 0.) + max(sa.item() - TAU_ARC, 0.)
                if viol < fb["viol"]:
                    fb.update(viol=viol, x=xp.detach().clone(), sv=sv.item(), sa=sa.item())
                ok = (sv.item() <= TAU_VAE) and (sa.item() <= TAU_ARC)
                if ok and float(cost) < best["cost"]:
                    best.update(cost=float(cost), x=xp.detach().clone(), sv=sv.item(), sa=sa.item())
                    ok_any = True

        if ok_any: hi = min(hi, c); c = (lo + hi) / 2
        else: lo = max(lo, c); c = (lo + hi) / 2 if hi < float("inf") else c * 10

    if best["x"] is not None:
        xadv = best["x"]; is_success = True
    else:
        xadv = fb["x"]; is_success = False

    xadv_np = (xadv[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype("uint8")
    
    psnr_val = calc_psnr(img_np, xadv[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    ssim_val = calc_ssim_tensor(x, xadv)

    return {
        "sid": sid,
        "xadv_pil": Image.fromarray(xadv_np),
        "clean_pil": img,
        "step1_grad_norm": step1_grad_norm,
        "s_arc_eot": best["sa"] if best["sa"] is not None else fb["sa"],
        "s_vae": best["sv"] if best["sv"] is not None else fb["sv"],
        "success": is_success,
        "psnr": psnr_val,
        "ssim": ssim_val
    }

# Setup SimSwap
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
target_path = f"{CS_DIR}/src_celebahq/img00000005.png"
tf = transforms.Compose([transforms.ToTensor(), transforms.Resize([256, 256])])
img_att = tf(Image.open(target_path).convert('RGB'))[None].cuda()

def run_simswap_for_image(img_pil, out_tmp_path):
    img_pil.save(out_tmp_path)
    swapped_path = out_tmp_path.replace(".png", "_simswap.png")
    save_image(denorm(simswap_fake(img_att, Image2tensor(out_tmp_path).cuda(), simG)), swapped_path)
    return swapped_path

# Setup InstantID
sys.path.insert(0, f"{BASE_DIR}/Instant/InstantID-faceswap")
from diffusers.utils import load_image
from diffusers.models import ControlNetModel
from diffusers import LCMScheduler
from pipeline_stable_diffusion_xl_instantid_inpaint import StableDiffusionXLInstantIDInpaintPipeline
from faceswap import resize_img, prepareMaskAndPoseAndControlImage

controlnet = ControlNetModel.from_pretrained(f"{BASE_DIR}/swap_runners/checkpoints/ControlNetModel", torch_dtype=torch.float16, use_safetensors=True)
pipe = StableDiffusionXLInstantIDInpaintPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0', controlnet=controlnet, torch_dtype=torch.float16)
pipe.cuda(); pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_ip_adapter_instantid(f"{BASE_DIR}/swap_runners/checkpoints/ip-adapter.bin")
pipe.load_lora_weights(f"{BASE_DIR}/swap_runners/checkpoints/pytorch_lora_weights.safetensors")
pipe.fuse_lora()

pose_image = load_image(target_path)
pfi = app.get(np.array(pose_image.convert("RGB"))[:, :, ::-1])
pfi = sorted(pfi, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
images, position = prepareMaskAndPoseAndControlImage(pose_image, pfi, 60, 40, True)
mask_ii, pose_pp, control_image = images
NEG = '(lowres, low quality, worst quality:1.2), (text:1.2), watermark, deformed, ugly, disfigured'

def run_instantid_for_image(img_pil, out_tmp_path):
    img_pil.save(out_tmp_path)
    swapped_path = out_tmp_path.replace(".png", "_iid.png")
    emb = get_face_emb(out_tmp_path)
    if emb is None: return None
    res_img = pipe(prompt='', negative_prompt=NEG, image_embeds=emb, control_image=control_image, image=pose_pp,
                   mask_image=mask_ii, controlnet_conditioning_scale=0.8, strength=0.7, ip_adapter_scale=0.3,
                   num_inference_steps=int(math.ceil(3/0.7)), guidance_scale=0.0).images[0]
    x, y, w, h = position; pose2 = pose_image.copy(); pose2.paste(res_img.resize((w,h)), (x,y)); pose2.save(swapped_path)
    return swapped_path

# Run Ablation Study over 5 samples
SAMPLES = ['img00000000', 'img00000001', 'img00000002', 'img00000003', 'img00000004']

print("=== Starting Ablation Study: Condition A (Random Start OFF) vs Condition B (Random Start ON) ===", flush=True)

tmp_dir = "/tmp/ablation_rs"
os.makedirs(tmp_dir, exist_ok=True)

results_A = []
results_B = []

for sid in SAMPLES:
    clean_src_path = f"{CS_DIR}/src_celebahq/{sid}.png"
    ref_emb = get_face_emb(clean_src_path)

    # Condition A: Random Start OFF (Pure C&W)
    res_a = run_attack_sample(sid, use_random_start=False)
    p_a = f"{tmp_dir}/{sid}_A.png"
    ss_path_a = run_simswap_for_image(res_a["xadv_pil"], p_a)
    iid_path_a = run_instantid_for_image(res_a["xadv_pil"], p_a)
    
    ism_sim_a = cos_sim(ref_emb, get_face_emb(ss_path_a))
    ism_iid_a = cos_sim(ref_emb, get_face_emb(iid_path_a)) if iid_path_a else None
    
    res_a["ism_simswap"] = ism_sim_a
    res_a["ism_instantid"] = ism_iid_a
    results_A.append(res_a)
    print(f"[OFF] {sid} | GradNorm: {res_a['step1_grad_norm']:.4f} | s_arc: {res_a['s_arc_eot']:.4f} | PSNR: {res_a['psnr']:.2f}dB | SimSwap ISM: {ism_sim_a:.4f} | InstantID ISM: {ism_iid_a:.4f}", flush=True)

    # Condition B: Random Start ON (Ours)
    res_b = run_attack_sample(sid, use_random_start=True)
    p_b = f"{tmp_dir}/{sid}_B.png"
    ss_path_b = run_simswap_for_image(res_b["xadv_pil"], p_b)
    iid_path_b = run_instantid_for_image(res_b["xadv_pil"], p_b)
    
    ism_sim_b = cos_sim(ref_emb, get_face_emb(ss_path_b))
    ism_iid_b = cos_sim(ref_emb, get_face_emb(iid_path_b)) if iid_path_b else None
    
    res_b["ism_simswap"] = ism_sim_b
    res_b["ism_instantid"] = ism_iid_b
    results_B.append(res_b)
    print(f"[ON ] {sid} | GradNorm: {res_b['step1_grad_norm']:.4f} | s_arc: {res_b['s_arc_eot']:.4f} | PSNR: {res_b['psnr']:.2f}dB | SimSwap ISM: {ism_sim_b:.4f} | InstantID ISM: {ism_iid_b:.4f}", flush=True)

def summarize(res_list):
    gn = np.mean([r["step1_grad_norm"] for r in res_list])
    sa = np.mean([r["s_arc_eot"] for r in res_list])
    reach = np.mean([1.0 if r["success"] else 0.0 for r in res_list]) * 100.0
    psnr = np.mean([r["psnr"] for r in res_list])
    ssim = np.mean([r["ssim"] for r in res_list])
    sim_ism = np.mean([r["ism_simswap"] for r in res_list if r["ism_simswap"] is not None])
    iid_ism = np.mean([r["ism_instantid"] for r in res_list if r["ism_instantid"] is not None])
    return {
        "grad_norm": gn,
        "s_arc": sa,
        "reachability": reach,
        "psnr": psnr,
        "ssim": ssim,
        "sim_ism": sim_ism,
        "iid_ism": iid_ism
    }

sum_A = summarize(results_A)
sum_B = summarize(results_B)

table_md = f"""# C&W Optimization Random Start ON/OFF Ablation Study Results

| Condition | Step 1 Grad Norm (mean) | Final s_arc_eot (mean) | Target Tau Reachability (%) | Protection PSNR (dB) | Protection SSIM | Final Swapped ISM - SimSwap (mean) | Final Swapped ISM - InstantID (mean) |
|---|---|---|---|---|---|---|---|
| **Condition A (OFF / Pure C&W)** | {sum_A['grad_norm']:.4f} | {sum_A['s_arc']:.4f} | {sum_A['reachability']:.1f}% | {sum_A['psnr']:.2f} | {sum_A['ssim']:.4f} | {sum_A['sim_ism']:.4f} | {sum_A['iid_ism']:.4f} |
| **Condition B (ON / Ours η=4/255)** | **{sum_B['grad_norm']:.4f}** | **{sum_B['s_arc']:.4f}** | **{sum_B['reachability']:.1f}%** | **{sum_B['psnr']:.2f}** | **{sum_B['ssim']:.4f}** | **{sum_B['sim_ism']:.4f}** | **{sum_B['iid_ism']:.4f}** |
"""

print("\n" + "="*80)
print(table_md)
print("="*80)

out_md_path = f"{CS_DIR}/results/ablation_random_start_results.md"
os.makedirs(f"{CS_DIR}/results", exist_ok=True)
with open(out_md_path, "w") as f:
    f.write(table_md)

print(f"Results saved to {out_md_path}")
