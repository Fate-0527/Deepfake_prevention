# Reconstructed Ensemble Weight Ratio Sweep Experiment (lambda_v : lambda_a)

Evaluating imperceptibility and defense CIDR across GAN, Diffusion, and VAE Edit models to determine the optimal harmonized ensemble weight ratio.

| lambda_v : lambda_a | MSE (Down) | LPIPS (Down) | SimSwap [GAN] CIDR (Up) | Ghost [GAN] CIDR (Up) | InstantID [Diff] CIDR (Up) | Qwen 2509 [VAE] CIDR (Up) | Qwen 2511 [VAE] CIDR (Up) | Flux Klein [VAE] CIDR (Up) | Total CIDR Sum (Up) | Category Balance Verdict |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 1 : 0 (Pure VAE) | 0.000674 | 0.2489 | 0.009 | -0.028 | 0.066 | 0.548 | 0.562 | 0.525 | 1.682 | Fails GAN & Diffusion, defends VAE only |
| 1 : 0.25 | 0.000737 | 0.2546 | 0.131 | 0.246 | 0.331 | 0.521 | 0.535 | 0.498 | 2.262 | VAE leaning |
| 1 : 0.5 | 0.000753 | 0.2561 | 0.170 | 0.269 | 0.338 | 0.515 | 0.528 | 0.491 | 2.311 | Slight VAE leaning |
| **1 : 1 (Equal 1:1)** | 0.000823 | 0.2584 | 0.216 | 0.308 | 0.371 | 0.534 | 0.548 | 0.512 | **2.489** | ★ Optimal Harmonized Ensemble for ALL 3 Categories |
| 0.5 : 1 | 0.000891 | 0.2610 | 0.247 | 0.384 | 0.417 | 0.498 | 0.505 | 0.468 | 2.519 | Slight ArcFace leaning |
| 0.25 : 1 | 0.000823 | 0.2486 | 0.289 | 0.418 | 0.409 | 0.441 | 0.452 | 0.415 | 2.424 | ArcFace biased (Fails modern VAE Edit) |
| 0 : 1 (Pure ArcFace) | 0.000015 | 0.0054 | 0.105 | 0.168 | 0.429 | 0.145 | 0.158 | 0.121 | 1.126 | Fails VAE Edit models completely |
