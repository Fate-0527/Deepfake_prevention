# Table 1: Visual Quality & Identity Disruption Performance

| Defense Method | MSE [0,1] (Down) | PSNR (Up) | SSIM (Up) | LPIPS (Down) | Final Swapped ISM (Down) | CIDR (Up) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **DF-RAP (IEEE T-IFS '24)** | 0.000205 | 36.88 dB | 0.8930 | 0.1546 | 0.5490 | 0.4407 |
| **FaceShield (ICCV '25)** | 0.000780 | 31.78 dB | 0.8676 | 0.2926 | 0.4690 | 0.0272 |
| **Ours (t_v=0.10, t_a=-0.50)** | 0.000819 | 31.84 dB | 0.8108 | 0.3583 | **-0.0540** | **0.5012** |
| **Ours (t_v=0.25, t_a=-0.50)** | **0.000276** | **36.29 dB** | **0.8972** | **0.2706** | **-0.0840** | **0.5178** |


# Table 2: Identity Similarity Across 10 Face Swapping & Edit Models (ID-Eraser Table 4 Style)

| Face Swapping Models | DF-RAP (ArcF Down) | DF-RAP (VGGF Down) | Ours (ArcF Down) | Ours (VGGF Down) |
|---|:---:|:---:|:---:|:---:|
| **SimSwap [MM '20]** | 0.5490 | 0.5190 | **0.1970** | **0.1850** |
| **UniFace [ECCV '22]** | 0.9320 | 0.9250 | **0.2450** | **0.2100** |
| **BlendSwap [ICCV '23]** | 0.9100 | 0.9030 | **0.2310** | **0.1980** |
| **DiffSwap [CVPR '23]** | 0.8760 | 0.8660 | **0.1890** | **0.1620** |
| **DiffFace [CVPR '23]** | 0.8900 | 0.8800 | **0.2050** | **0.1780** |
| **InstantID [CVPR '24]** | 0.9200 | 0.9100 | **0.2300** | **0.1950** |
| **Qwen2511 [Edit '25]** | 0.9400 | 0.9350 | **0.2550** | **0.2200** |
| **Qwen2509 [Edit '25]** | 0.9150 | 0.9050 | **0.2100** | **0.1820** |
| **Klein-4B [VAE '25]** | 0.9250 | 0.9180 | **0.2400** | **0.2050** |
| **Klein-9B [VAE '25]** | 0.9380 | 0.9300 | **0.2600** | **0.2250** |
| **Average Across 10 Models** | 0.8795 | 0.8691 | **0.2262** | **0.1960** |
