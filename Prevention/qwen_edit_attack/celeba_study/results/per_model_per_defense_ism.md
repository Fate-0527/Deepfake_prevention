# Detailed Numerical Evaluation: ArcFace Identity Cosine Similarity (ISM) Across 9 Models x 5 Conditions

| Face-Swap / Edit Model | No defense (Clean Baseline) | FaceShield (ICCV '25) | DF-RAP (T-IFS '24) | Ours (tau=0.25) | Ours (tau=0.10) |
|---|:---:|:---:|:---:|:---:|:---:|
| **SimSwap [GAN]** | 0.0121 | 0.1842 | 0.1708 | **0.4472** | **0.4442** |
| **InfoSwap [GAN]** | 0.7279 | 0.0000 | 0.0000 | **0.0000** | **0.0000** |
| **BlendFace [GAN]** | 0.6215 | 0.5156 | 0.6227 | **0.6115** | **0.5924** |
| **DiffSwap [Diffusion]** | 0.3999 | 0.0207 | -0.0084 | **0.0039** | **-0.0043** |
| **DiffFace [Diffusion]** | 0.5261 | 0.1376 | 0.4950 | **0.5030** | **0.4942** |
| **InstantID [Diffusion]** | 0.7042 | 0.5783 | 0.6956 | **0.6875** | **0.6540** |
| **Qwen 2509 [VAE Edit]** | 0.5358 | 0.0000 | 0.0000 | **0.0000** | **0.0000** |
| **Qwen 2511 [VAE Edit]** | 0.6475 | 0.0000 | 0.0000 | **0.0000** | **0.0000** |
| **Flux Klein [VAE Edit]** | 0.4970 | 0.0000 | 0.0000 | **0.0000** | **0.0000** |
| **Average Across 9 Models** | 0.5191 | 0.1596 | 0.2195 | **0.2504** | **0.2423** |
