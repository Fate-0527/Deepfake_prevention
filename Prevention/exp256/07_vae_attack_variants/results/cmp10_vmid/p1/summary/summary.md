# vmid 8칸 요약 — FaceShield ε12 대비 (n = 1장 × 10모델, 런 `vmid256_p1`)

승 = 모델별 CIDR 이 FaceShield ε12 보다 큼(소수 셋째 자리). 표 1 통과 = 보호본 PSNR·SSIM 모두 FaceShield 이상. 인식률 = 보호본 합성이 소스로 인식된 (모델, 장) 비율 — 낮을수록 방어 성공.

## 칸별

| 칸 | 보호본 PSNR | SSIM | 표 1 | CIDR 평균 | GAN | Diff | DiT | FS12 대비 승(/10) | 이긴 모델 | IR-SE50 인식률 FAR0.1% | ArcFace 인식률 FAR0.1% |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---|---:|---:|
| FaceShield ε12 | 35.96 | 0.9597 | – | 0.207 | 0.327 | 0.190 | 0.128 | – | – | 70% | 70% |
| Qwen·Mask·r50 | 35.15 | 0.9039 | 미달 | 0.262 | 0.306 | 0.231 | 0.254 | 6 | blendswap, instantid, diffswap, qwen2509, qwen2511, klein9b | 90% | 60% |
| Qwen·Mask·IRSE | 35.45 | 0.9040 | 미달 | 0.246 | 0.292 | 0.243 | 0.215 | 7 | simswap, blendswap, instantid, diffswap, diffface, qwen2511, klein9b | 70% | 80% |
| Qwen·NoMask·r50 | 34.25 | 0.8512 | 미달 | 0.261 | 0.311 | 0.230 | 0.246 | 5 | blendswap, instantid, diffswap, qwen2511, klein9b | 90% | 50% |
| Qwen·NoMask·IRSE | 34.42 | 0.8503 | 미달 | 0.230 | 0.283 | 0.237 | 0.185 | 5 | blendswap, instantid, diffface, qwen2511, klein9b | 70% | 80% |
| FLUX·Mask·r50 | 42.74 | 0.9846 | 통과 | 0.252 | 0.279 | 0.246 | 0.237 | 6 | blendswap, instantid, diffswap, qwen2511, klein4b, klein9b | 70% | 50% |
| FLUX·Mask·IRSE | 45.39 | 0.9891 | 통과 | 0.247 | 0.267 | 0.234 | 0.241 | 6 | instantid, diffswap, diffface, qwen2511, klein4b, klein9b | 60% | 60% |
| FLUX·NoMask·r50 | 42.46 | 0.9833 | 통과 | 0.292 | 0.325 | 0.280 | 0.276 | 6 | blendswap, instantid, diffswap, qwen2511, klein4b, klein9b | 60% | 70% |
| FLUX·NoMask·IRSE | 45.37 | 0.9893 | 통과 | 0.230 | 0.274 | 0.244 | 0.187 | 6 | simswap, instantid, diffswap, diffface, klein4b, klein9b | 60% | 70% |

보호 없음(clean, 이 런의 원본 합성) 인식률: IR-SE50 FAR0.1% 90% · ArcFace FAR0.1% 100%

## 얼굴 인식률 — 세 운용점 (IR-SE50 / ArcFace)

| 칸 | IR-SE50 EER | IR-SE50 FAR1% | IR-SE50 FAR0.1% | ArcFace EER | ArcFace FAR1% | ArcFace FAR0.1% |
|---|---:|---:|---:|---:|---:|---:|
| 보호 없음(clean) | 100% | 100% | 90% | 100% | 100% | 100% |
| FaceShield ε12 | 100% | 90% | 70% | 100% | 90% | 70% |
| Qwen·Mask·r50 | 100% | 100% | 90% | 100% | 80% | 60% |
| Qwen·Mask·IRSE | 90% | 80% | 70% | 80% | 80% | 80% |
| Qwen·NoMask·r50 | 100% | 100% | 90% | 100% | 70% | 50% |
| Qwen·NoMask·IRSE | 90% | 90% | 70% | 90% | 80% | 80% |
| FLUX·Mask·r50 | 90% | 80% | 70% | 90% | 70% | 50% |
| FLUX·Mask·IRSE | 90% | 70% | 60% | 90% | 90% | 60% |
| FLUX·NoMask·r50 | 90% | 80% | 60% | 100% | 90% | 70% |
| FLUX·NoMask·IRSE | 80% | 70% | 60% | 90% | 90% | 70% |

## 요인별 효과 (그 수준의 4칸 평균)

| 요인 | 수준 | 칸 수 | 보호본 PSNR | SSIM | CIDR 평균 | GAN | Diff | DiT | FS12 대비 승(평균 /10) | IR-SE50 인식률 FAR0.1% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VAE | Qwen (τ_vae .35) | 4 | 34.82 | 0.8774 | 0.250 | 0.298 | 0.235 | 0.225 | 5.8 | 80% |
| VAE | FLUX (τ_vae .10) | 4 | 43.99 | 0.9866 | 0.255 | 0.286 | 0.251 | 0.235 | 6.0 | 62% |
| 얼굴 마스크 | 켬 | 4 | 39.68 | 0.9454 | 0.252 | 0.286 | 0.239 | 0.236 | 6.2 | 72% |
| 얼굴 마스크 | 끔 | 4 | 39.13 | 0.9185 | 0.253 | 0.298 | 0.248 | 0.223 | 5.5 | 70% |
| 신원 인코더 | r50 | 4 | 38.65 | 0.9307 | 0.267 | 0.305 | 0.247 | 0.253 | 5.8 | 78% |
| 신원 인코더 | IRSE-101 | 4 | 40.16 | 0.9332 | 0.238 | 0.279 | 0.240 | 0.207 | 6.0 | 65% |

FaceShield ε12 기준: 보호본 PSNR 35.96 · SSIM 0.9597 · CIDR 평균 0.207 (GAN 0.327 · Diff 0.190 · DiT 0.128) · IR-SE50 인식률 FAR0.1% 70%

