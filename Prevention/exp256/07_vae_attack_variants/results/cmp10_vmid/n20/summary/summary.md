# vmid 8칸 요약 — FaceShield ε12 대비 (n = 20장 × 10모델, 런 `vmid256_n20`)

승 = 모델별 CIDR 이 FaceShield ε12 보다 큼(소수 셋째 자리). 표 1 통과 = 보호본 PSNR·SSIM 모두 FaceShield 이상. 인식률 = 보호본 합성이 소스로 인식된 (모델, 장) 비율 — 낮을수록 방어 성공.

## 칸별

| 칸 | 보호본 PSNR | SSIM | 표 1 | CIDR 평균 | GAN | Diff | DiT | FS12 대비 승(/10) | 이긴 모델 | IR-SE50 인식률 FAR0.1% | ArcFace 인식률 FAR0.1% |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---|---:|---:|
| FaceShield ε12 | 36.62 | 0.9592 | – | 0.271 | 0.362 | 0.258 | 0.211 | – | – | 60% | 63% |
| Qwen·Mask·r50 | 37.24 | 0.9370 | 미달 | 0.295 | 0.334 | 0.269 | 0.286 | 7 | blendswap, instantid, diffswap, qwen2509, qwen2511, klein4b, klein9b | 55% | 30% |
| Qwen·Mask·IRSE | 37.50 | 0.9369 | 미달 | 0.289 | 0.337 | 0.279 | 0.259 | 5 | simswap, diffface, qwen2509, klein4b, klein9b | 56% | 58% |
| Qwen·NoMask·r50 | 34.80 | 0.8749 | 미달 | 0.306 | 0.335 | 0.281 | 0.303 | 7 | blendswap, instantid, diffswap, qwen2509, qwen2511, klein4b, klein9b | 56% | 26% |
| Qwen·NoMask·IRSE | 34.86 | 0.8736 | 미달 | 0.304 | 0.360 | 0.288 | 0.274 | 7 | simswap, diffswap, diffface, qwen2509, qwen2511, klein4b, klein9b | 55% | 56% |
| FLUX·Mask·r50 | 43.14 | 0.9858 | 통과 | 0.282 | 0.280 | 0.238 | 0.315 | 5 | blendswap, instantid, diffswap, klein4b, klein9b | 52% | 38% |
| FLUX·Mask·IRSE | 44.76 | 0.9888 | 통과 | 0.283 | 0.294 | 0.266 | 0.288 | 4 | simswap, diffface, klein4b, klein9b | 49% | 53% |
| FLUX·NoMask·r50 | 42.91 | 0.9842 | 통과 | 0.280 | 0.282 | 0.241 | 0.307 | 5 | blendswap, instantid, diffswap, klein4b, klein9b | 52% | 36% |
| FLUX·NoMask·IRSE | 44.50 | 0.9875 | 통과 | 0.276 | 0.291 | 0.268 | 0.272 | 4 | simswap, diffface, klein4b, klein9b | 52% | 54% |

보호 없음(clean, 이 런의 원본 합성) 인식률: IR-SE50 FAR0.1% 88% · ArcFace FAR0.1% 88%

## 얼굴 인식률 — 세 운용점 (IR-SE50 / ArcFace)

| 칸 | IR-SE50 EER | IR-SE50 FAR1% | IR-SE50 FAR0.1% | ArcFace EER | ArcFace FAR1% | ArcFace FAR0.1% |
|---|---:|---:|---:|---:|---:|---:|
| 보호 없음(clean) | 96% | 94% | 88% | 98% | 94% | 88% |
| FaceShield ε12 | 81% | 74% | 60% | 78% | 70% | 63% |
| Qwen·Mask·r50 | 80% | 71% | 55% | 59% | 46% | 30% |
| Qwen·Mask·IRSE | 75% | 68% | 56% | 73% | 66% | 58% |
| Qwen·NoMask·r50 | 76% | 68% | 56% | 58% | 45% | 26% |
| Qwen·NoMask·IRSE | 71% | 67% | 55% | 70% | 64% | 56% |
| FLUX·Mask·r50 | 72% | 64% | 52% | 56% | 50% | 38% |
| FLUX·Mask·IRSE | 63% | 57% | 49% | 65% | 59% | 53% |
| FLUX·NoMask·r50 | 74% | 66% | 52% | 58% | 51% | 36% |
| FLUX·NoMask·IRSE | 66% | 61% | 52% | 66% | 61% | 54% |

## 요인별 효과 (그 수준의 4칸 평균)

| 요인 | 수준 | 칸 수 | 보호본 PSNR | SSIM | CIDR 평균 | GAN | Diff | DiT | FS12 대비 승(평균 /10) | IR-SE50 인식률 FAR0.1% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VAE | Qwen (τ_vae .35) | 4 | 36.10 | 0.9056 | 0.299 | 0.342 | 0.279 | 0.281 | 6.5 | 55% |
| VAE | FLUX (τ_vae .10) | 4 | 43.83 | 0.9866 | 0.280 | 0.287 | 0.253 | 0.296 | 4.5 | 51% |
| 얼굴 마스크 | 켬 | 4 | 40.66 | 0.9621 | 0.287 | 0.312 | 0.263 | 0.287 | 5.2 | 53% |
| 얼굴 마스크 | 끔 | 4 | 39.27 | 0.9301 | 0.292 | 0.317 | 0.269 | 0.289 | 5.8 | 54% |
| 신원 인코더 | r50 | 4 | 39.52 | 0.9455 | 0.291 | 0.308 | 0.257 | 0.303 | 6.0 | 54% |
| 신원 인코더 | IRSE-101 | 4 | 40.40 | 0.9467 | 0.288 | 0.321 | 0.275 | 0.273 | 5.0 | 53% |

FaceShield ε12 기준: 보호본 PSNR 36.62 · SSIM 0.9592 · CIDR 평균 0.271 (GAN 0.362 · Diff 0.258 · DiT 0.211) · IR-SE50 인식률 FAR0.1% 60%

