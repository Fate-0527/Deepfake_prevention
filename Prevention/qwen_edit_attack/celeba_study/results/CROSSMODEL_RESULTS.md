# 크로스모델 일반화 — 우리 CW-VAE 보호가 다른 편집/스왑 모델에서도 통하는가

최종 갱신: 2026-07-28. Blackwell 실행, `results/cross_report.txt` 원본. [[cross-model-benchmark-setup]] 기반.

## 핵심: 6개 대상 모델 = VAE 인코더 단 2종
sha256 검증 완료:
- **Qwen VAE** (`AutoencoderKLQwenImage` 16ch): Qwen2511, Qwen2509 — **sha256 완전 동일**.
- **FLUX VAE** (`AutoencoderKL` 16ch): Step1X, BAGEL, OmniGen2, FLUX-Kontext — 동일 weight(저장 정밀도만 차이).

→ **함의**: VAE에 CW-L2를 한 번 걸면 그 VAE를 공유하는 모델 전체에 white-box. "Flux 전용 가드"가 따로 필요 없음. 단일모델 연구로는 못 하는 주장.

## 실행 가능 집합 (headswap + Blackwell 구동)
| 모델 | VAE | 관계 | headswap | 비고 |
|---|---|---|---|---|
| Qwen2511 | Qwen | 결합, 본실험 | ✅ BFS v5 | 완료(main) |
| **Qwen2509** | Qwen | 결합, 형제 | ✅ BFS v4 | **본 실행** |
| **OmniGen2** | FLUX | 분리, 다른 아키 | ✅ | **본 실행** (신원 약함) |
| BAGEL | FLUX | 결합 | ❌ | flash-attn(sm_120) 빌드 필요 — 미실행 |
| FLUX-Kontext | FLUX | — | ❌ | 2장 입력 불가(diffusers 0.39 batch축) |
| Step1X | FLUX | — | ❌ | ref_images 단일 PIL만 |

## 결과 (ISM/CIDR, antelopev2 ArcFace, 유효셋=ISM_clean≥0.30)
| 모델 | VAE | N (유효) | ISM_clean | ISM_prot | **CIDR** | 보호율(ISM<0.3) |
|---|---|---|---|---|---|---|
| **Qwen2511** (본실험) | Qwen | 199 (153) | 0.605 | 0.197 | **0.513** | **77%** |
| **Qwen2509** (유효셋) | Qwen | 60 (51) | 0.540 | 0.215 | **0.402** | **72.5%** |
| Qwen2509 (전체) | Qwen | 60 | 0.494 | 0.196 | 0.366 | 76.7% |
| OmniGen2 (전체) | FLUX | 89 (5) | 0.141 | 0.077 | 0.087 | 98.9%* |
| OmniGen2 (유효셋) | FLUX | 89 (5) | 0.361 | 0.081 | 0.303* | 100%* |

\* OmniGen2 수치는 신뢰 불가 — 아래 해석 참조.

## 해석

### ① Qwen2509 = 공유 VAE 계열 내 일반화 성공 ✅
- 같은 Qwen VAE(sha256 동일)에 건 τ0.10 보호본을 **형제 모델 2509(다른 버전, BFS v4 LoRA)** 에 적용.
- clean 신원 0.540(충실한 headswap) → 보호 후 0.215, **보호율 72.5%** = **본실험 2511(77%)과 거의 동일**.
- CIDR 0.402가 2511(0.513)보다 낮은 건 2509의 clean 신원(0.540)이 2511(0.605)보다 낮기 때문(CIDR은 제거할 신원량에 상한). 보호 효율 자체는 동등.
- **결론**: 보호가 특정 모델의 downstream 생성기에 과적합된 게 아니라, VAE를 공유하는 다른 생성기에서도 그대로 작동.

### ② OmniGen2 = identity-CIDR 부적합, 출력교란으로 재정의
- clean headswap ISM **0.141** → 89개 중 신원이 실제로 옮겨진 소스가 **5개뿐**. instruction 편집기는 "닮은 새 얼굴"을 생성할 뿐 신원충실도 낮음(Qwen은 BFS LoRA로 신원충실).
- 따라서 CIDR 0.303(n=5)·보호율 99%는 **표본 부족 + 애초에 약한 신원**이라 무의미.
- 대신 **출력교란 지표**(clean-swap vs prot-swap): LPIPS 0.419 / SSIM 0.509 (→ [[CROSSMODEL_FINDING]]). 보호가 FLUX-VAE 생성기의 출력을 **크게 바꾸긴 함**(신원 보호가 아니라 출력 변화).

## 한 줄 결론
> **공유 VAE 축(Qwen2511↔2509)에서 우리 보호는 깨끗하게 일반화**(CIDR 0.40–0.51, 보호율 73–77%). 아키텍처가 다른 FLUX VAE(OmniGen2)는 편집기 자체의 신원충실도가 낮아 identity 비교엔 부적합하나, 보호는 출력을 크게 교란(LPIPS 0.42). BAGEL/FLUX-Kontext/Step1X는 headswap 코드 제약으로 미실행.

## 산출물
- Qwen2509 스왑: `outputs/swaps_2509_{clean,prot}` (60+60), 러너 `swap/swap_2509.py`(BFS v4 2509 LoRA), 지표 `eval/cross_ism.py`.
- OmniGen2 스왑: `outputs/swaps_omnigen2_celeba_{clean,prot}` (89+89).
- 원본 로그: `results/cross_report.txt`.
