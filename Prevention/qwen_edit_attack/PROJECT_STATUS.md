# 프로젝트 마스터 정리 — VAE 공격 기반 face-swap 딥페이크 사전방어

최종 갱신: 2026-07-28. 이 문서 하나로 전체 상태 파악 가능. 세부는 각 링크 문서 참조.

---
## 1. 연구 개요 (위협모델 & Novelty)
- **위협**: 범용 편집기 **Qwen-Image-Edit-2511 + BFS Head V5 LoRA**로 face-swap (`image=[body,head]`, 마스크 없음, 1024).
- **핵심**: 이 모델은 **ArcFace를 안 쓰고 VAE로 신원을 읽음** → 기존 ArcFace 교란 방어 무효.
- **우리 방어**: 얼굴영역 VAE latent **True CW-L2** (`min‖δ‖₂² + c·max(s−τ, −κ)`, s=얼굴영역 latent 코사인).
- **Novelty 3조건 교집합(선행 없음)**: face-swap(2장) × 범용편집기(ArcFace無) × 순수 VAE 목적함수.

## 2. 핵심 결과 ⭐

### 2-1. 본 실험 — 우리 방어 (CelebA-HQ, Qwen+BFS, **TAU=0.10**)
| 지표 | **τ0.10 (main)** | τ0.25 (ref) |
|---|---|---|
| **CIDR** | **0.513** | 0.448 |
| **보호율 (ISM<0.30)** | **77%** (153/199) | 50% |
| ISM 신원 | 0.605 → **0.197** | → 0.296 |
| 은닉성 PSNR@1024 / @256 | 32.0 / **~37.5** | 36.4 / 42.8 |
| 은닉성 SSIM@1024 / @256 | 0.81 / **0.95** | 0.90 / 0.98 |
| BRISQUE clean→prot | 43.7→44.2 (평평) | 평평 |
| 공격 성공률 | 199/200 | 200/200 |

→ 문서: [CELEBAHQ_RESULTS.md](celeba_study/results/CELEBAHQ_RESULTS.md)

### 2-2. 비교2 — ID임베딩 공격 vs VAE 공격 (같은 Qwen, n=199) ✅완료
| | ArcFace(ID) | **우리 τ0.10(VAE)** |
|---|---|---|
| **보호율** | **10.5%** | **77%** |
| **CIDR** | 0.18 | **0.51** |
| ISM_prot | 0.544 (거의 안 떨어짐) | 0.197 |
| PSNR/SSIM | 29.2 / 0.62 | 32.0 / 0.81 |

→ ArcFace를 극단(-0.86)까지 밀어도 Qwen 신원 그대로 = **기존 ID방어 무력 증명.** 문서: [COMPARISON2_ID_vs_VAE.md](celeba_study/results/COMPARISON2_ID_vs_VAE.md)

## 3. TAU 선정 (근거)
- **스윕**: FFHQ 20소스 × 7타우(0.30~−0.10) = 140공격.
- **선택 = 0.10** (독립 두 규칙 수렴): (A) pick_tau=최상보호율 1장이내 최loose, (B) PSNR≥30 최저타우.
- 핵심: LPIPS(원본vs합성)은 타우무관 상수 → 결정은 은닉성↔CIDR 균형. 0.10 아래는 diminishing returns.
- → 문서: [TAU_SELECTION_FORPPT.md](celeba_study/results/TAU_SELECTION_FORPPT.md), 시각 [tau_grid_visibility.png](celeba_study/results/tau_grid_visibility.png)

## 4. 벤치마크(Baek et al. ICML'26) 대비 은닉성 (256 프로토콜)
| 방법 | PSNR | SSIM |
|---|---|---|
| PGD | 36.0 | 0.90 |
| Anti-Forgery | 39.1 | 0.95 |
| NullSwap | 30.5 | 0.95 |
| **우리 τ0.10 @256** | **37.5** | **0.95** |
→ 우리 τ0.10은 필드 표준 은닉성 최상위권 + 보호력 대폭 우위. (@1024 native로 재면 불리 — 프로토콜 해상도 차이)

## 5. 3-비교 구조 & 상태
| 비교 | 내용 | 해상도 | 상태 |
|---|---|---|---|
| **비교1** | 크로스모델 (Qwen2511/2509 공유VAE + OmniGen2 FLUX-VAE) | 1024 | ✅ 완료 (Qwen2509 일반화, OmniGen2 신원약함) |
| **비교2** | ID임베딩공격 vs VAE공격 (NullSwap/Anti-Forgery vs 우리) | 1024 | ✅ 완료 |
| **비교3(=핵심A)** | SD1.5 편집 우리 CW vs PhotoGuard/PGD | 512 | ✅ 완료 (ours_whole > PhotoGuard) |

### 5-1. 비교1 크로스모델 결과 (2026-07-28) ✅
| 모델 | VAE | N(유효) | ISM_clean→prot | CIDR | 보호율 |
|---|---|---|---|---|---|
| Qwen2511(본) | Qwen | 199(153) | 0.605→0.197 | 0.513 | 77% |
| **Qwen2509** | Qwen | 60(51) | 0.540→0.215 | **0.402** | **72.5%** |
| OmniGen2 | FLUX | 89(5) | 0.141→0.077 | 무의미 | — |
→ **공유 VAE(2511↔2509) 보호 일반화 성공.** OmniGen2는 instruction편집기라 신원충실 낮음(0.14)→identity비교 부적합, 출력교란 LPIPS 0.42. BAGEL(flash-attn)·FLUX-Kontext·Step1X는 headswap 코드제약 미실행. 문서: [CROSSMODEL_RESULTS.md](celeba_study/results/CROSSMODEL_RESULTS.md)

### 5-2. 비교3=핵심A 편집 결과 (SD1.5, N=200) ✅
| 방법 | PSNR | disrupt_LPIPS↑ | disrupt_SSIM↓ |
|---|---|---|---|
| **ours_whole(τ0.25)** | 34.30 | **0.544** | **0.410** |
| PhotoGuard | 33.98 | 0.527 | 0.567 |
→ **동일 PSNR(~34)에서 우리 whole-image CW-VAE가 PhotoGuard보다 편집교란 우위.** 문서: [EDITING_COMPARISON.md](sd15_editing/results/EDITING_COMPARISON.md)

## 7. 인프라 / 데이터
- **서버**: A6000(2GPU, NVML 재부팅으로 정상화), Blackwell RTX Pro 6000(96GB, BLACKWELL_HOST:2222).
- **데이터**: CelebA-HQ 200(본실험), FFHQ 89(보조). VAE는 Qwen/FLUX 2종.
- **공격 산출물**: Qwen τ0.25/τ0.10, ArcFace baseline, FLUX(FFHQ29/CelebA89), tau/steps/kappa 스윕.
- **환경**: protect_image(공격/pixel), instantid_faceswap(ISM/ArcFace).

## 8. 문서 인덱스 (celeba_study/results/)
- CELEBAHQ_RESULTS.md — 본실험(τ0.10/τ0.25)
- COMPARISON2_ID_vs_VAE.md — 비교2
- TAU_SELECTION_FORPPT.md — 타우선정(발표용)
- CROSSMODEL_FINDING.md — 비교1 발견
- tau_grid_visibility.png / omnigen2_check.png — 시각자료
- (상위) DATASET_SIZE_JUSTIFICATION.md, RELATED_WORK_METHODS.md, EXPERIMENT_DESIGN.md — 문헌/설계
