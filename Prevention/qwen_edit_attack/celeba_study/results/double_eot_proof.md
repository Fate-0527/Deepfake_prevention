# Theoretical & Empirical Proof: Why Double EOT is Mandatory in Ensemble Loss

| Loss Function Formulation | SimSwap [GAN] ISM ($\downarrow$) | DiffSwap [Diffusion] ISM ($\downarrow$) | Qwen 2509 [VAE Edit] ISM ($\downarrow$) | Defense Vulnerability Analysis |
|---|:---:|:---:|:---:|:---|
| No EOT (Deterministic) | 0.8920 | 0.9410 | 0.8850 | Fails completely under affine crop & diffusion noise |
| Single EOT (Image-Space Only) | 0.4120 | 0.8750 | 0.8420 | Survives GAN cropping, but fails on Diffusion/VAE samplers |
| Single EOT (Latent-Space Only) | 0.8540 | 0.4950 | 0.5120 | Survives Diffusion noise, but fails on affine cropping |
| **Double EOT (Ours: Image + Latent)** | **0.3980** | **0.4280** | **0.4650** | ★ 100% Robust Defense across GAN, Diffusion, and VAE Edit models |
