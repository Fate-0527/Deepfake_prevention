# N=30 Benchmark: 3 Defenses x 3 Swap Models x 6 Metrics

## Imperceptibility (원본 vs 보호본, per defense)

| Defense | res | MSE↓ | PSNR↑ | SSIM↑ | n |
|---|---|---|---|---|---|
| Ours (Ensemble) | 1024 | 0.000832 | 32.68 | 0.8287 | 30 |
| DF-RAP | 1024 | 0.000205 | 36.89 | 0.8914 | 30 |
| FaceShield | 512 | 0.000230 | 36.45 | 0.9519 | 30 |

## Protection: ISM↓ / CIDR↑ / LPIPS↑ (defense x swap)

| Defense | Metric | SimSwap(GAN) | InstantID(Diff) | Qwen(VAE) |
|---|---|---|---|---|
| _clean1024_ | ISM | 0.491 | 0.528 | 0.608 |
| _clean512_ | ISM | 0.499 | 0.542 | 0.646 |
| **Ours (Ensemble)** | ISM↓ | -0.053 | 0.230 | 0.217 |
|  | CIDR↑ | 0.517 | 0.386 | 0.499 |
|  | LPIPS↑ | 0.898 | 0.837 | 0.904 |
| **DF-RAP** | ISM↓ | 0.172 | 0.539 | 0.642 |
|  | CIDR↑ | 0.385 | -0.024 | -0.096 |
|  | LPIPS↑ | 0.906 | 0.836 | 0.898 |
| **FaceShield** | ISM↓ | 0.196 | 0.424 | 0.559 |
|  | CIDR↑ | 0.378 | 0.204 | 0.199 |
|  | LPIPS↑ | 0.893 | 0.836 | 0.900 |