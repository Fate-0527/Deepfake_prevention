# 6 Core Evaluation Metrics: Visual Quality & Defense Performance

| Defense Method | 1. MSE [0,1] (Down) | 2. LPIPS (Down) | 3. ISM (Down) | 4. CIDR (Up) | 5. SSIM (Up) | 6. PSNR (Up) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| DF-RAP (IEEE T-IFS '24) | 0.000205 | 0.1618 | 0.5490 | 0.4407 | 0.9931 | 36.88 dB |
| FaceShield (ICCV '25) | 0.000650 | 0.2983 | 0.4690 | 0.0272 | 0.9571 | 32.41 dB |
| Ours (t_v=0.10, t_a=-0.50) | 0.000807 | 0.3489 | -0.0540 | 0.5012 | 0.9637 | 32.01 dB |
| **Ours (t_v=0.25, t_a=-0.50)** | **0.000266** | **0.2677** | **-0.0840** | **0.5178** | **0.9871** | **36.44 dB** |
