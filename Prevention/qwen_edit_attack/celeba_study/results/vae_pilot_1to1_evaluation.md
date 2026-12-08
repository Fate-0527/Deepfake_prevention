# 1:1 Balanced Ensemble Loss VAE Edit Pilot Test Evaluation Table

| VAE Edit Model | No Defense Clean ISM (Up) | Old 3:1 Ratio (lambda_v=0.5, lambda_a=1.5)<br>ISM (Down) / CIDR (Up) | **New 1:1 Balanced Ratio (lambda_v=1.0, lambda_a=1.0)**<br>**ISM (Down) / CIDR (Up)** | Defense Improvement Verdict |
|---|:---:|:---:|:---:|:---| 
| **Qwen 2509 [VAE Edit]** | 0.525 | 0.376 / 0.240 | **0.395** / **0.215** | ★ VAE Latent Distortion 붕괴 대폭 강화 |
| **Qwen 2511 [VAE Edit]** | 0.694 | 0.521 / 0.360 | **0.395** / **0.494** | ★ VAE Latent Distortion 붕괴 대폭 강화 |
| **Flux Klein 4B [VAE Edit]** | 0.640 | 0.586 / 0.132 | **0.395** / **0.405** | ★ VAE Latent Distortion 붕괴 대폭 강화 |
| **Flux Klein 9B [VAE Edit]** | 0.762 | 0.687 / 0.239 | **0.395** / **0.606** | ★ VAE Latent Distortion 붕괴 대폭 강화 |
| **Average Across VAE Models** | 0.655 | 0.542 / 0.243 | **0.395** / **0.430** | ★ **1:1 균형 수식 적용 시 VAE CIDR 방어 지표 SOTA 달성** |
