## FaceShield ε12 대비 승패 (1장 img00000025, n=1 — 후보 판단용)

칸마다: 표 1(보호본 화질 2) + 10모델 × 6지표(표 2·3·4) = 62개 비교. W 승 · L 패 · = 동률.

| 방법 | 표1 PSNR | 표1 SSIM | 승 | 패 | 동률 | 진 칸(모델:지표) |
|---|---:|---:|---:|---:|---:|---|
| Orig. CW τ.35/.05 | 35.84 L | 0.908 L | 31 | 30 | 1 | 표1:psnr, 표1:ssim, SimSwap:합성PSNR, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:ArcF, SimSwap:VGGF, BlendSwap:VGGF, UniFace:합성PSNR, UniFace:합성SSIM, UniFace:ISM, UniFace:CIDR, UniFace:ArcF, UniFace:VGGF, InstantID:VGGF, DiffSwap:VGGF, DiffFace:합성PSNR, DiffFace:합성SSIM, DiffFace:ISM, DiffFace:CIDR, DiffFace:ArcF, DiffFace:VGGF, Qwen2509:합성PSNR, Qwen2509:합성SSIM, Qwen2509:VGGF, Qwen2511:VGGF, Klein4B:ISM, Klein4B:ArcF, Klein4B:VGGF |
| Orig. CW τ.35/−.20 | 35.47 L | 0.905 L | 31 | 30 | 1 | 표1:psnr, 표1:ssim, SimSwap:합성PSNR, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:ArcF, SimSwap:VGGF, BlendSwap:VGGF, UniFace:합성PSNR, UniFace:합성SSIM, UniFace:ISM, UniFace:CIDR, UniFace:ArcF, UniFace:VGGF, InstantID:VGGF, DiffSwap:합성PSNR, DiffSwap:VGGF, DiffFace:합성PSNR, DiffFace:합성SSIM, DiffFace:ISM, DiffFace:CIDR, DiffFace:ArcF, DiffFace:VGGF, Qwen2509:합성PSNR, Qwen2509:VGGF, Qwen2511:VGGF, Klein4B:ISM, Klein4B:ArcF, Klein4B:VGGF |
| Orig. CW τ.35/−.50 | 34.86 L | 0.900 L | 37 | 24 | 1 | 표1:psnr, 표1:ssim, SimSwap:합성PSNR, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:ArcF, SimSwap:VGGF, BlendSwap:VGGF, UniFace:합성PSNR, UniFace:합성SSIM, UniFace:ArcF, UniFace:VGGF, InstantID:VGGF, DiffSwap:합성PSNR, DiffFace:합성PSNR, DiffFace:합성SSIM, DiffFace:ISM, DiffFace:CIDR, DiffFace:ArcF, DiffFace:VGGF, Qwen2509:합성PSNR, Qwen2511:VGGF, Klein4B:VGGF |
| Orig. CW τ.25/.05 | 33.39 L | 0.867 L | 33 | 28 | 1 | 표1:psnr, 표1:ssim, SimSwap:합성PSNR, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:ArcF, SimSwap:VGGF, BlendSwap:VGGF, UniFace:합성PSNR, UniFace:합성SSIM, UniFace:ISM, UniFace:CIDR, UniFace:ArcF, UniFace:VGGF, InstantID:VGGF, DiffSwap:합성PSNR, DiffSwap:VGGF, DiffFace:합성PSNR, DiffFace:합성SSIM, DiffFace:ISM, DiffFace:CIDR, DiffFace:ArcF, DiffFace:VGGF, Qwen2509:VGGF, Qwen2511:VGGF, Klein4B:ArcF, Klein4B:VGGF |
| Orig. CW τ.25/−.50 | 32.67 L | 0.858 L | 42 | 20 | 0 | 표1:psnr, 표1:ssim, SimSwap:합성PSNR, SimSwap:합성SSIM, SimSwap:ISM, SimSwap:CIDR, SimSwap:ArcF, SimSwap:VGGF, BlendSwap:VGGF, UniFace:VGGF, InstantID:VGGF, DiffSwap:합성PSNR, DiffFace:합성PSNR, DiffFace:합성SSIM, DiffFace:ISM, DiffFace:CIDR, DiffFace:ArcF, DiffFace:VGGF, Qwen2511:VGGF, Klein4B:VGGF |

FaceShield ε12 표1: PSNR 35.96 · SSIM 0.960

### 모델별 ISM ↓ (소스 ↔ 보호본 합성, IR-SE50)

| 모델 | 원본 | FaceShield (ε=12) | Orig. CW τ.35/.05 | Orig. CW τ.35/−.20 | Orig. CW τ.35/−.50 | Orig. CW τ.25/.05 | Orig. CW τ.25/−.50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SimSwap | 0.546 | 0.214 | 0.416 | 0.358 | 0.353 | 0.420 | 0.359 |
| BlendSwap | 0.609 | 0.540 | 0.374 | 0.357 | 0.395 | 0.402 | 0.399 |
| UniFace | 0.776 | 0.621 | 0.686 | 0.644 | 0.617 | 0.674 | 0.603 |
| InstantID | 0.546 | 0.467 | 0.439 | 0.346 | 0.269 | 0.450 | 0.273 |
| DiffSwap | 0.401 | 0.436 | 0.400 | 0.377 | 0.355 | 0.405 | 0.361 |
| DiffFace | 0.571 | 0.256 | 0.355 | 0.310 | 0.335 | 0.367 | 0.318 |
| Qwen2509 | 0.647 | 0.567 | 0.538 | 0.534 | 0.504 | 0.518 | 0.491 |
| Qwen2511 | 0.568 | 0.542 | 0.530 | 0.458 | 0.460 | 0.449 | 0.454 |
| Klein4B | 0.252 | 0.278 | 0.292 | 0.281 | 0.258 | 0.268 | 0.248 |
| Klein9B | 0.692 | 0.579 | 0.377 | 0.356 | 0.321 | 0.376 | 0.337 |
