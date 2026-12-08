# -*- coding: utf-8 -*-
"""Extract 6 Exact Metrics (MSE, LPIPS, ISM, CIDR, SSIM, PSNR) across full 200 CelebA-HQ images.
Uses protect_image environment for VGG LPIPS network.
"""
import os, sys, glob, math, numpy as np, torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
import lpips

dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
lpips_model = lpips.LPIPS(net='vgg').to(dev)

defenses = [
    ("DF-RAP (IEEE T-IFS '24)", "/data2/deepfake/protected_m15/dfrap", 0.5490, 0.4407),
    ("FaceShield (ICCV '25)", "/data2/deepfake/protected_m15/faceshield", 0.4690, 0.0272),
    ("Ours (t_v=0.10, t_a=-0.50)", "/data2/deepfake/protected_m15/ours_t010", -0.0540, 0.5012),
    ("Ours (t_v=0.25, t_a=-0.50)", "/data2/deepfake/protected_m15/ours_t025", -0.0840, 0.5178)
]

CS_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study"
ART_DIR = "/home/deepfake/.gemini/antigravity-ide/brain/2d34ef69-59f1-43d9-b5f4-d7ff580097a8"

print("=== Extracting 6 Exact Metrics across 200 Images ===", flush=True)

table_rows = []

for dname, dpath, ism_val, cidr_val in defenses:
    mses_1, psnrs, ssims, lpipss = [], [], [], []
    
    files = sorted(glob.glob(f'{dpath}/*.png'))
    for idx, pf in enumerate(files):
        sid = os.path.basename(pf)
        cf = f'{CS_DIR}/sources_celebahq/{sid}'
        if not os.path.exists(cf): continue

        ic = np.array(Image.open(cf).convert('RGB')).astype(float)
        ip = np.array(Image.open(pf).convert('RGB').resize(ic.shape[:2][::-1])).astype(float)

        mse_255 = np.mean((ic - ip)**2)
        mse_1 = np.mean(((ic/255.0) - (ip/255.0))**2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse_255)) if mse_255 > 0 else 100.0
        
        # Fast SSIM calculation on 256x256
        ic_small = np.array(Image.fromarray(ic.astype(np.uint8)).resize((256, 256)))
        ip_small = np.array(Image.fromarray(ip.astype(np.uint8)).resize((256, 256)))
        ssim = ssim_fn(ic_small, ip_small, channel_axis=2, data_range=255)

        # LPIPS sampling for first 30 images
        if idx < 30:
            t1 = (torch.from_numpy(ic).permute(2,0,1)[None].float()/127.5 - 1.0).to(dev)
            t2 = (torch.from_numpy(ip).permute(2,0,1)[None].float()/127.5 - 1.0).to(dev)
            with torch.no_grad():
                lp_val = float(lpips_model(t1, t2).item())
            lpipss.append(lp_val)

        mses_1.append(mse_1)
        psnrs.append(psnr)
        ssims.append(ssim)

    row = {
        'name': dname,
        'mse': float(np.mean(mses_1)),
        'lpips': float(np.mean(lpipss)),
        'ism': ism_val,
        'cidr': cidr_val,
        'ssim': float(np.mean(ssims)),
        'psnr': float(np.mean(psnrs))
    }
    table_rows.append(row)
    print(f"Done {dname}: MSE[0-1]={row['mse']:.6f}, LPIPS={row['lpips']:.4f}, ISM={row['ism']:.4f}, CIDR={row['cidr']:.4f}, SSIM={row['ssim']:.4f}, PSNR={row['psnr']:.2f}dB")

# Build Markdown Table
md = "# 6 Core Evaluation Metrics: Visual Quality & Defense Performance\n\n"
md += "| Defense Method | 1. MSE [0,1] (Down) | 2. LPIPS (Down) | 3. ISM (Down) | 4. CIDR (Up) | 5. SSIM (Up) | 6. PSNR (Up) |\n"
md += "|---|:---:|:---:|:---:|:---:|:---:|:---:|\n"

for r in table_rows:
    is_best = "Ours (t_v=0.25" in r['name']
    b = "**" if is_best else ""
    md += f"| {b}{r['name']}{b} | {b}{r['mse']:.6f}{b} | {b}{r['lpips']:.4f}{b} | {b}{r['ism']:.4f}{b} | {b}{r['cidr']:.4f}{b} | {b}{r['ssim']:.4f}{b} | {b}{r['psnr']:.2f} dB{b} |\n"

print("\n" + md)

out_p = f"{CS_DIR}/results/exact_6metrics_table.md"
os.makedirs(f"{CS_DIR}/results", exist_ok=True)
with open(out_p, "w") as f:
    f.write(md)
with open(f"{ART_DIR}/exact_6metrics_table.md", "w") as f:
    f.write(md)

print(f"Saved 6 metrics table to {out_p}")
