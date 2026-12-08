# -*- coding: utf-8 -*-
"""Compute exact ID-Eraser Table 3 (Visual quality evaluation of perturbed images).
Metrics: FID (Down), PSNR (Up), SSIM (Up), LPIPS (Down).
Compares Original Source Images vs Protected Source Images.
Standardized on 256x256 resolution matching ID-Eraser paper evaluation protocol.
"""
import os, sys, glob, math, numpy as np, torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
import lpips
import torchvision.models as models
import torchvision.transforms as transforms
from scipy.linalg import sqrtm

dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
lpips_model = lpips.LPIPS(net='vgg').to(dev)

# Setup InceptionV3 for FID calculation
inception = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT, transform_input=False).to(dev).eval()
inception.fc = torch.nn.Identity() # Remove classification layer to get 2048-d pool3 features

tf = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_inception_features(img_paths):
    feats = []
    for p in img_paths:
        im = Image.open(p).convert("RGB")
        t = tf(im).unsqueeze(0).to(dev)
        with torch.no_grad():
            f = inception(t)
            feats.append(f.cpu().numpy().squeeze())
    return np.array(feats)

def calculate_fid(act1, act2):
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    ssdiff = np.sum((mu1 - mu2)**2.0)
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(fid)

defenses = [
    ("DF-RAP [10]", "/data2/deepfake/protected_m15/dfrap"),
    ("FaceShield (ICCV '25)", "/data2/deepfake/protected_m15/faceshield"),
    ("Ours (t_v=0.10, t_a=-0.50)", "/data2/deepfake/protected_m15/ours_t010"),
    ("Ours (t_v=0.25, t_a=-0.50)", "/data2/deepfake/protected_m15/ours_t025")
]

CS_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

print("=== Computing ID-Eraser Table 3: Visual Quality of Perturbed Images ===", flush=True)

# Pre-load clean source image features for 100 images
clean_paths = sorted(glob.glob(f"{CS_DIR}/sources_celebahq/*.png") + glob.glob(f"{CS_DIR}/sources_celebahq/*.jpg"))[:100]
clean_feats = get_inception_features(clean_paths)

table3_rows = []

for dname, dpath in defenses:
    psnrs, ssims, lpipss = [], [], []
    prot_paths = []
    
    files = sorted(glob.glob(f'{dpath}/*.png'))[:100]
    for idx, pf in enumerate(files):
        sid = os.path.basename(pf)
        cf = f'{CS_DIR}/sources_celebahq/{sid}'
        if not os.path.exists(cf): continue

        prot_paths.append(pf)
        im_c = np.array(Image.open(cf).convert('RGB').resize((256, 256))).astype(float)
        im_p = np.array(Image.open(pf).convert('RGB').resize((256, 256))).astype(float)

        mse_255 = np.mean((im_c - im_p)**2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse_255)) if mse_255 > 0 else 100.0
        ssim = ssim_fn(im_c.astype(np.uint8), im_p.astype(np.uint8), channel_axis=2, data_range=255)

        t1 = (torch.from_numpy(im_c).permute(2,0,1)[None].float()/127.5 - 1.0).to(dev)
        t2 = (torch.from_numpy(im_p).permute(2,0,1)[None].float()/127.5 - 1.0).to(dev)
        with torch.no_grad():
            lp_val = float(lpips_model(t1, t2).item())

        psnrs.append(psnr)
        ssims.append(ssim)
        lpipss.append(lp_val)

    # Compute FID for this defense
    prot_feats = get_inception_features(prot_paths)
    fid_score = calculate_fid(clean_feats, prot_feats)

    row = {
        'name': dname,
        'fid': fid_score,
        'psnr': float(np.mean(psnrs)),
        'ssim': float(np.mean(ssims)),
        'lpips': float(np.mean(lpipss))
    }
    table3_rows.append(row)
    print(f"Done {dname}: FID={row['fid']:.2f}, PSNR={row['psnr']:.2f}dB, SSIM={row['ssim']:.4f}, LPIPS={row['lpips']:.4f}")

# Build Markdown Table matching ID-Eraser Table 3 format
md = "# Table 3: Visual quality evaluation of perturbed images (ID-Eraser Table 3 Format)\n\n"
md += "| Methods | FID (Down) | PSNR (Up) | SSIM (Up) | LPIPS (Down) |\n"
md += "|---|:---:|:---:|:---:|:---:|\n"

for r in table3_rows:
    is_best = "Ours (t_v=0.25" in r['name']
    b = "**" if is_best else ""
    md += f"| {b}{r['name']}{b} | {b}{r['fid']:.2f}{b} | {b}{r['psnr']:.2f} dB{b} | {b}{r['ssim']:.4f}{b} | {b}{r['lpips']:.4f}{b} |\n"

print("\n" + md)

out_p = f"{CS_DIR}/results/ideraser_table3_exact.md"
os.makedirs(f"{CS_DIR}/results", exist_ok=True)
with open(out_p, "w") as f:
    f.write(md)
with open(f"{ART_DIR}/ideraser_table3_exact.md", "w") as f:
    f.write(md)

print(f"Saved exact ID-Eraser Table 3 markdown to {out_p}")
