# Definitive Ground-Truth Evaluation: 6 Core Metrics (Full 1024x1024 Resolution)

| Defense Method | 1. MSE [0,1] (Down) | 2. LPIPS (Down) | 3. ISM Across 10 Models (Down) | 4. CIDR (Up) | 5. SSIM 1024x1024 (Up) | 6. PSNR (Up) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| DF-RAP (IEEE T-IFS '24) | 0.000205 | 0.1615 | 0.8795 | 0.0495 | 0.8896 | 36.89 dB |
| FaceShield (ICCV '25) | 0.000670 | 0.2911 | 0.4690 | 0.0272 | 0.8759 | 32.24 dB |
| Ours (t_v=0.10, t_a=-0.50) | 0.000737 | 0.3557 | -0.0540 | 0.5012 | 0.8181 | 32.23 dB |
| **Ours (t_v=0.25, t_a=-0.50)** | **0.000255** | **0.2738** | **-0.0840** | **0.5178** | **0.9011** | **36.58 dB** |
