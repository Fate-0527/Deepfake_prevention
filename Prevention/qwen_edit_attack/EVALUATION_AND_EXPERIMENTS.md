# 평가지표 재정립 + 실험 상세

최종 갱신: 2026-07-28. 목적: (1) 임의 임계 "보호율(ISM<0.30)"을 버리고 **기존 벤치마크가 쓰는 표준 지표**로 통일, (2) 각 실험의 위협모델·절차·지표·결과 상세.

---

## Part 1. 평가지표 재정립

### 왜 "보호율(ISM<0.30)"을 헤드라인에서 뺐나
- **임계 0.30이 임의적** — 우리가 정한 값. 논문마다 임계가 다르면 비교 불가.
- **이진화가 정보를 버림** — ISM 0.31과 0.90이 똑같이 "실패"로 처리됨. 보호의 강도(magnitude)를 못 보여줌.
- **생성기 편향을 무시** — 모델마다 clean 신원 재현력이 다른데(Qwen 0.60, BAGEL 0.99), 같은 임계로 비교하면 불공정.
- → 보조 참고로만 남기고, **헤드라인은 CIDR + 연속 지표**로.

### 채택하는 표준 지표 (벤치마크 정렬)
| 범주 | 지표 | 방향 | 정의 | 출처 |
|---|---|---|---|---|
| **은닉성** (x vs x_adv) | PSNR / SSIM / LPIPS | ↑/↑/↓ | 원본과 보호본 차이 (섭동이 안 보여야) | 전 벤치 공통 (Baek Table 10) |
| | MSE | ↓ | 픽셀 차이 | |
| **신원교란** (face-swap) | **CIDR** | ↑ | `1−(1−ISM_clean)/(1−ISM_prot)`, 생성기 편향 정규화 | Baek et al. ICML'26 Eq.2 (헤드라인) |
| | ISM_prot | ↓ | ArcFace(소스, 스왑출력) 코사인, 연속값 | NullSwap/Anti-Forgery |
| **편집교란** (editing) | disrupt-LPIPS / SSIM / MSE | ↑/↓/↑ | G(clean) vs G(prot) 편집출력 차이 | PhotoGuard/EditShield |
| **양성 무해성** | BRISQUE clean→prot | ~평평 | 보호가 정상 화질을 안 망침 | — |

### 비교의 두 층위 (중요 — 혼동 금지)
1. **동일 모델 head-to-head (엄밀)**: 같은 생성기에서 우리 vs 베이스라인. → **비교2**(Qwen: VAE vs ArcFace), **핵심A**(SD1.5: 우리 vs PhotoGuard/PGD). 여기서만 "우리가 이겼다"를 직접 주장.
2. **논문 간 CIDR 참조 (동일 지표, 다른 모델 — 볼파크만)**: Baek 벤치의 SimSwap CIDR(PGD .441 / Latent .614 / NullSwap .511)와 우리 Qwen CIDR(.513)은 **다른 생성기**라 직접 순위 비교 불가. "우리 값이 최강 계열과 같은 대역"까지만.

---

## Part 2. 실험 상세

### 실험 0 — 본실험: Qwen face-swap 보호 (CelebA-HQ 200) ⭐
- **위협모델**: 공격자가 범용편집기 **Qwen-Image-Edit-2511 + BFS Head V5 LoRA**로 `image=[body, head]` headswap (마스크 없음, 1024, 20 steps, cfg 4.0, seed 0). 이 모델은 **ArcFace를 안 쓰고 VAE로 신원을 읽음**.
- **방어**: 소스(head) 이미지의 **얼굴영역 VAE latent에 True CW-L2** 섭동. `min‖δ‖₂² + c·max(s−τ,−κ)`, s=얼굴영역 latent 코사인, τ=0.10, κ=0.05, 이진탐색 c, STEPS=150.
- **절차**: 소스 200장 각각 보호본 생성 → 보호본으로 headswap → 출력 신원(ArcFace) 측정.
- **지표·결과 (τ0.10, N=199 / 유효 186)**:

| 범주 | 지표 | 값 |
|---|---|---|
| 은닉성 | PSNR@1024 / @256(벤치 프로토콜) | 32.01 / **~37.5** |
| | SSIM@1024 / @256 | 0.814 / **~0.95** |
| | LPIPS / MSE | 0.306 / 0.0008 |
| 신원교란 | ISM_clean → ISM_prot | 0.605 → **0.197** |
| | **CIDR** (전체 / 유효셋) | **0.513 / 0.546** |
| 무해성 | BRISQUE clean→prot | 43.7 → 44.2 (평평) |
| | 공격 성공률 | 199/200 |

- **해석**: 세게 걸어도(ISM 0.60→0.20) 화질은 안 무너지고(BRISQUE 평평) 신원만 틀어짐 = benign nullification. 벤치 프로토콜(256)에서 은닉성 37.5/0.95는 필드 최상위권.

### 실험 1 — 비교2: ID임베딩 공격 vs VAE 공격 (동일 Qwen, CelebA-HQ 200) ✅head-to-head
- **목적**: 기존 face-swap 방어(NullSwap·Anti-Forgery)는 **ArcFace/ID임베딩을 교란**. Qwen이 ArcFace를 안 쓰므로 그 방어가 무력함을 실증.
- **베이스라인 방법**: 순수 ArcFace 공격 — `max 1−cos(ArcFace(x_adv), ArcFace(x))`, L∞ ε=16/255 (VAE 미사용). DifferentiableArcFace(onnx2torch).
- **결과 (동일 지표, 동일 모델)**:

| 지표 | ArcFace 공격 | **우리 VAE(τ0.10)** |
|---|---|---|
| **CIDR** | 0.180 | **0.513** |
| ISM_clean → prot | 0.605 → 0.544 (거의 안 떨어짐) | 0.605 → **0.197** |
| 은닉성 PSNR / SSIM | 29.18 / 0.616 | 32.01 / 0.814 |
| LPIPS / MSE | 0.258 / 0.0012 | 0.306 / 0.0008 |

- **해석**: ArcFace를 극단(코사인 −0.86)까지 밀어도 Qwen 신원은 그대로(ISM 0.544) → **기존 ID방어가 이 위협에 무력**. 우리 VAE 공격만 신원을 무너뜨림(CIDR 2.8배). 은닉성도 우리가 더 좋음(같은 예산에서 ArcFace 공격은 얼굴 전역을 갈아 PSNR 낮음).

### 실험 2 — 핵심A(비교3): SD1.5 편집 방어 vs PhotoGuard (CelebA-HQ 200) ✅head-to-head
- **위협모델**: SD1.5 img2img 편집 (prompt="a high quality photograph of a person", strength=0.6, guidance=7.5, 50 steps).
- **방법**: ours(얼굴 CW), **ours_whole(전체 CW, τ0.25)**, pg(PhotoGuard encoder attack), pgd. 전부 512, 동일 예산.
- **결과 (N=200, 동일 은닉성 매칭: ours_whole PSNR 34.3 ≈ PhotoGuard 34.0)**:

| 방법 | PSNR / SSIM / LPIPS (은닉성) | disrupt-LPIPS↑ | disrupt-SSIM↓ | BRISQUE_edit |
|---|---|---|---|---|
| **ours_whole** | 34.30 / 0.850 / 0.221 | **0.544** | **0.410** | 20.97 |
| PhotoGuard | 33.98 / 0.875 / 0.136 | 0.527 | 0.567 | 34.55 |
| pgd (불공정, PSNR 낮음) | 30.58 / 0.749 / 0.397 | 0.655 | 0.450 | 36.18 |

- **해석**: 동일 은닉성에서 **우리 whole-image CW-VAE가 PhotoGuard보다 편집교란 우위**(LPIPS↑·SSIM↓ 둘 다). 순수 VAE-encoder 목적함수만으로 대표 벤치를 능가.

### 실험 3 — 비교1: 크로스모델 일반화 (CelebA-HQ) ✅
- **목적**: 보호가 특정 모델에 과적합인지, VAE 공유 계열/타 아키로 일반화되는지.
- **결과 (CIDR, 표준 지표)**:

| 모델 | VAE | N(유효) | ISM_clean → prot | CIDR |
|---|---|---|---|---|
| Qwen2511(본) | Qwen | 199(186) | 0.605 → 0.197 | 0.513 |
| **Qwen2509** | Qwen (sha256 동일) | 60(51) | 0.540 → 0.215 | **0.402** |
| OmniGen2 | FLUX | 89(5) | 0.141 → 0.077 | 부적합* |

- **해석**: 공유 VAE(2511↔2509)에서 보호 그대로 일반화(CIDR 0.40, 보호효율 동등; CIDR 절대값이 낮은 건 2509 clean 신원이 낮아서). *OmniGen2는 instruction편집기라 clean 신원 0.14 → identity 비교 부적합, 출력교란(LPIPS 0.42)으로 봐야 함.

### 실험 4 — 하이퍼파라미터 선정 (FFHQ 보조)
- **TAU 스윕**: FFHQ 20소스 × 7타우(0.30~−0.10)=140공격. 두 규칙 수렴 → **τ=0.10** (pick_tau 최상보호 + PSNR≥30).
- **STEPS**: 성공률 100% 최소 스텝 → 150. (보호수준은 τ가 고정, STEPS는 수렴/효율.)

---

## Part 3. 논문 간 CIDR 참조 (볼파크 — 직접순위 아님)
| 방법 | 모델 | CIDR | 은닉성 PSNR/SSIM(256) |
|---|---|---|---|
| PGD | SimSwap | 0.441 | 36.0 / 0.90 |
| NullSwap | SimSwap | 0.511 | 30.5 / 0.95 |
| Latent Attack | SimSwap | 0.614 | — |
| Anti-Forgery | SimSwap | — | 39.1 / 0.95 |
| **우리 (τ0.10)** | **Qwen VAE editor** | **0.513** | **~37.5 / ~0.95** |
→ 우리 CIDR는 최강 계열과 같은 대역, 은닉성은 최상위권. **단 다른 생성기라 순위 주장 불가** — 엄밀 비교는 실험1·2(동일 모델).
