## FaceShield ε12 대비 승패 (1장 img00000025, n=1 — 후보 판단용)

칸마다: 표 1(보호본 화질 2) + 10모델 × 6지표(표 2·3·4) = 62개 비교. W 승 · L 패 · = 동률.

| 방법 | 표1 PSNR | 표1 SSIM | 승 | 패 | 동률 | 진 칸(모델:지표) |
|---|---:|---:|---:|---:|---:|---|
| CW r50 τ.35/.05 (T5) | 35.84 L | 0.908 L | 31 | 30 | 1 | 표1:psnr, 표1:ssim, SimSwap:합성PSNR, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:ArcF, SimSwap:VGGF, BlendSwap:VGGF, UniFace:합성PSNR, UniFace:합성SSIM, UniFace:ISM, UniFace:CIDR, UniFace:ArcF, UniFace:VGGF, InstantID:VGGF, DiffSwap:VGGF, DiffFace:합성PSNR, DiffFace:합성SSIM, DiffFace:ISM, DiffFace:CIDR, DiffFace:ArcF, DiffFace:VGGF, Qwen2509:합성PSNR, Qwen2509:합성SSIM, Qwen2509:VGGF, Qwen2511:VGGF, Klein4B:ISM, Klein4B:ArcF, Klein4B:VGGF |
| CW r50 τ.35/−.20 | 35.47 L | 0.905 L | 31 | 30 | 1 | 표1:psnr, 표1:ssim, SimSwap:합성PSNR, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:ArcF, SimSwap:VGGF, BlendSwap:VGGF, UniFace:합성PSNR, UniFace:합성SSIM, UniFace:ISM, UniFace:CIDR, UniFace:ArcF, UniFace:VGGF, InstantID:VGGF, DiffSwap:합성PSNR, DiffSwap:VGGF, DiffFace:합성PSNR, DiffFace:합성SSIM, DiffFace:ISM, DiffFace:CIDR, DiffFace:ArcF, DiffFace:VGGF, Qwen2509:합성PSNR, Qwen2509:VGGF, Qwen2511:VGGF, Klein4B:ISM, Klein4B:ArcF, Klein4B:VGGF |
| CW r50 τ.35/−.50 | 34.86 L | 0.900 L | 37 | 24 | 1 | 표1:psnr, 표1:ssim, SimSwap:합성PSNR, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:ArcF, SimSwap:VGGF, BlendSwap:VGGF, UniFace:합성PSNR, UniFace:합성SSIM, UniFace:ArcF, UniFace:VGGF, InstantID:VGGF, DiffSwap:합성PSNR, DiffFace:합성PSNR, DiffFace:합성SSIM, DiffFace:ISM, DiffFace:CIDR, DiffFace:ArcF, DiffFace:VGGF, Qwen2509:합성PSNR, Qwen2511:VGGF, Klein4B:VGGF |
| CW IRSE τ.35/−.15 | 35.86 L | 0.909 L | 28 | 33 | 1 | 표1:psnr, 표1:ssim, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:ArcF, SimSwap:VGGF, BlendSwap:합성PSNR, BlendSwap:합성SSIM, BlendSwap:ISM, BlendSwap:CIDR, BlendSwap:ArcF, BlendSwap:VGGF, UniFace:합성PSNR, UniFace:합성SSIM, UniFace:ISM, UniFace:CIDR, UniFace:ArcF, UniFace:VGGF, InstantID:합성PSNR, InstantID:합성SSIM, InstantID:VGGF, DiffSwap:합성PSNR, DiffSwap:합성SSIM, DiffSwap:ISM, DiffSwap:ArcF, DiffSwap:VGGF, DiffFace:합성PSNR, DiffFace:합성SSIM, Qwen2511:VGGF, Klein4B:ISM, Klein4B:ArcF, Klein4B:VGGF |
| CW IRSE τ.35/−.30 | 35.58 L | 0.905 L | 28 | 33 | 1 | 표1:psnr, 표1:ssim, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:VGGF, BlendSwap:합성SSIM, BlendSwap:ArcF, BlendSwap:VGGF, UniFace:합성PSNR, UniFace:합성SSIM, UniFace:ISM, UniFace:CIDR, UniFace:ArcF, UniFace:VGGF, InstantID:합성PSNR, InstantID:합성SSIM, InstantID:VGGF, DiffSwap:합성PSNR, DiffSwap:합성SSIM, DiffSwap:ISM, DiffSwap:ArcF, DiffSwap:VGGF, DiffFace:합성PSNR, DiffFace:합성SSIM, Qwen2509:ISM, Qwen2509:CIDR, Qwen2509:ArcF, Qwen2509:VGGF, Qwen2511:VGGF, Klein4B:ISM, Klein4B:ArcF, Klein4B:VGGF |

FaceShield ε12 표1: PSNR 35.96 · SSIM 0.960

### 모델별 ISM ↓ (소스 ↔ 보호본 합성, IR-SE50)

| 모델 | 원본 | FaceShield (ε=12) | CW r50 τ.35/.05 (T5) | CW r50 τ.35/−.20 | CW r50 τ.35/−.50 | CW IRSE τ.35/−.15 | CW IRSE τ.35/−.30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SimSwap | 0.546 | 0.214 | 0.416 | 0.358 | 0.353 | 0.256 | 0.222 |
| BlendSwap | 0.609 | 0.540 | 0.374 | 0.357 | 0.395 | 0.546 | 0.535 |
| UniFace | 0.776 | 0.621 | 0.686 | 0.644 | 0.617 | 0.692 | 0.683 |
| InstantID | 0.546 | 0.467 | 0.439 | 0.346 | 0.269 | 0.461 | 0.448 |
| DiffSwap | 0.401 | 0.436 | 0.400 | 0.377 | 0.355 | 0.439 | 0.443 |
| DiffFace | 0.571 | 0.256 | 0.355 | 0.310 | 0.335 | 0.130 | -0.003 |
| Qwen2509 | 0.647 | 0.567 | 0.538 | 0.534 | 0.504 | 0.542 | 0.601 |
| Qwen2511 | 0.568 | 0.542 | 0.530 | 0.458 | 0.460 | 0.509 | 0.462 |
| Klein4B | 0.252 | 0.278 | 0.292 | 0.281 | 0.258 | 0.302 | 0.297 |
| Klein9B | 0.692 | 0.579 | 0.377 | 0.356 | 0.321 | 0.417 | 0.395 |
