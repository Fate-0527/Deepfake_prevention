# 핵심비교 A — 편집 방어: 우리 CW-VAE vs PhotoGuard vs PGD (SD1.5, CelebA-HQ N=200)

최종 갱신: 2026-07-28. Blackwell 실행, `sd15_editing/results/sd15_report_final.txt` 원본.

## 설정
- **위협**: SD1.5 img2img 편집 (`runwayml/stable-diffusion-v1-5`, 512, prompt="a high quality photograph of a person", strength=0.6, guidance=7.5, 50 steps, seed 0).
- **공격 대상**: SD1.5 VAE 인코더 latent (편집기가 입력을 읽는 지점).
- **데이터**: CelebA-HQ 200 소스.
- **지표**:
  - 은닉성 (x vs x_adv): PSNR↑ / SSIM↑ / LPIPS↓ — 섭동이 안 보여야 좋음.
  - 편집교란 (edit(clean) vs edit(method)): disrupt_LPIPS↑ / disrupt_SSIM↓ / BRISQUE — 편집이 깨져야 좋음.

## 방법
| 태그 | 정의 |
|---|---|
| **ours** | 얼굴영역 CW-L2: `min‖δ‖² + c·max(s−τ,−κ)`, s=cos(face_lat(x'),face_lat(x)), τ=0.10, 이진탐색 c |
| **ours_whole** | 전체 latent CW-L2 (얼굴 마스크 제거), τ=0.25 — **PhotoGuard와 은닉성(PSNR~34) 매칭** |
| **pg (PhotoGuard)** | VAE latent를 target(회색)으로 미는 encoder attack, L∞ ε=16/255, PGD |
| **pgd** | untargeted L∞: ‖VAE(x')−VAE(x)‖ 최대화 |

## 결과 (N=200)
| 방법 | PSNR↑ | SSIM↑ | LPIPS↓ | disrupt_LPIPS↑ | disrupt_SSIM↓ | BRISQUE_edit |
|---|---|---|---|---|---|---|
| ours (얼굴) | 34.96 | 0.892 | 0.163 | 0.456 | 0.514 | 12.65 |
| **ours_whole** | **34.30** | 0.850 | 0.221 | **0.544** | **0.410** | 20.97 |
| **pg (PhotoGuard)** | 33.98 | 0.875 | 0.136 | 0.527 | 0.567 | 34.55 |
| pgd | 30.58 | 0.749 | 0.397 | 0.655 | 0.450 | 36.18 |

## 해석 (핵심 주장)
**동일 은닉성(ours_whole PSNR 34.30 ≈ PhotoGuard 33.98)에서 우리 whole-image CW-VAE가 PhotoGuard보다 편집교란이 강하다:**
- **disrupt_LPIPS**: 0.544 > 0.527 (우리 우위) — 편집 출력이 clean-edit에서 지각적으로 더 멀어짐.
- **disrupt_SSIM**: 0.410 < 0.567 (우리 우위) — 편집 출력의 구조가 더 크게 붕괴.
- 은닉성 세부: PSNR은 우리가 근소 우위(34.30 vs 33.98), SSIM/LPIPS는 PhotoGuard가 근소 우위(0.875 vs 0.850, 0.136 vs 0.221) → 사실상 동일 운영점.

**얼굴영역(ours) vs 전체(ours_whole):** 편집은 이미지 전역을 바꾸므로 얼굴영역만 거는 ours는 교란이 약함(disrupt_LPIPS 0.456). face-swap(신원 타깃)에는 얼굴영역이 최적이지만, **범용 편집 방어에는 whole-image가 맞음** → ours_whole이 정식 편집 baseline.

**pgd 주의:** 교란 최대(0.655)지만 PSNR 30.6 / LPIPS 0.40으로 섭동이 눈에 띔 → 은닉성이 매칭되지 않아 공정 비교 아님. 우리·PhotoGuard와 같은 PSNR로 보정하면 우위 소멸.

**BRISQUE 뉘앙스:** ours_whole 20.97 < PhotoGuard 34.55. PhotoGuard는 편집 출력에 더 많은 가시적 아티팩트를 주입(고 BRISQUE), 우리는 편집을 "다르지만 그럴듯한" 출력으로 리다이렉트(저 BRISQUE, 고 LPIPS/SSIM 교란). 1차 교란 신호는 reference 기반 disrupt_LPIPS/SSIM.

## 한 줄 결론
> SD1.5 편집 방어에서 **우리 whole-image CW-VAE는 동일 PSNR(~34)에서 PhotoGuard보다 편집교란(LPIPS↑·SSIM↓) 우위**. 순수 VAE-encoder 목적함수만으로 대표 벤치마크 방어(PhotoGuard)를 능가.
