# 데이터셋 규모 결정 근거 (교수님 보고용)

> 작성 2026-07-25. 목적: proactive deepfake 방어 실험의 데이터셋 규모를 왜 이 정도로
> 설정했는지, 선행연구 대비 정당성을 정리.

---

## 결론 (요약)

1. **우리와 위협모델이 같은 선행연구(단일 추론 편집/스왑 방어 + 이미지별 최적화)는 42~60장을 씀.**
   → 우리 단일모델 본 실험(Qwen, **89장**)은 이 범위를 이미 상회.
2. **우리는 그중에서도 가장 큰 모델(20B, 선행연구의 ~860M 대비 20배 이상)을 공격**하므로
   이미지당 비용이 훨씬 크다 → 규모를 무한정 키울 수 없는 구조적 이유가 있음.
3. **크로스모델 실험(4모델)은 30~50장**이 선행연구와 정합적이며, 계산비용상 현실적.
4. 추가 제약: CIDR 지표가 신뢰되려면 각 모델이 원본을 실제로 재현하는 소스만 집계해야 함
   (§4) → "유효 표본"이 명목 표본보다 작아지므로, 명목 규모를 넉넉히 잡을 필요.

---

## 1. 선행연구 데이터셋 규모 — 위협모델별 분류

방어 연구는 **위협모델**이 두 갈래로 나뉘고, 우리는 그중 **그룹 A**에 속함.

### 그룹 A — 단일 추론(inference) 편집/스왑 방어 (우리와 동일)
공격자가 **프리즈된 모델에 이미지를 한 번 넣어** 결과를 뽑는 상황. 방어는 이미지별로
adversarial perturbation을 최적화. **우리 설정과 위협모델·방법론이 일치** → 직접 비교 대상.

| 논문 | 발표 | 데이터셋 | **규모** | 이미지당 시간 | 베이스 모델 |
|---|---|---|---|---|---|
| **PhotoGuard** | ICML 2023 | 커스텀 | **60장** | ~90초 | SD v1.5 (~860M) |
| **DiffusionGuard** | ICLR 2025 | 자체 벤치마크 | **42장** (얼굴32+사물5+동물5) | ~11초 | SD v1.5/2.0 인페인팅 |
| Mist | 2023 | — | — | ~23초 | SD (~860M) |
| AdvDM | 2023 | — | — | ~45초 | SD (~860M) |
| **우리 (단일모델)** | — | FFHQ | **89장** | **~4~13분** | **Qwen-Image-Edit 20B** |

### 그룹 B — 개인화/파인튜닝(DreamBooth류) 방어 (다른 위협모델, 참고용)
공격자가 피해자 사진 여러 장으로 **새 모델을 학습**시키는 상황. identity 단위로 세는 경향.
우리와 위협모델이 다르므로 규모를 직접 대입하긴 어렵고 보조 근거로만.

| 논문 | 데이터셋 | 규모 |
|---|---|---|
| Anti-DreamBooth (ICCV 2023) | CelebA-HQ, VGGFace2 | **50 identity** × 각 12장 (4장씩 3세트) |
| Anti-Diffusion (2025) | 튜닝: VGGFace2+CelebA-HQ / 편집: 혼합 | 튜닝 **100 identity** / **편집 50쌍** |
| HAAD (2025) | CelebA-HQ, WikiArt | **200장** (10명 × 20장) |

> ※ Anti-Diffusion의 **편집(editing) 실험 50쌍**이 우리(단일 추론 편집)와 위협모델이 가장 가까움.

### 우리가 따르는 평가 프로토콜
| Baek et al., *Proactive Defense Benchmark against Deepfake Generation* (ICML 2026) |
|---|
| 주 데이터셋 **CelebA-HQ (256×256로 리사이즈)**, 부록에서 FFHQ·VGGFace2-HQ 추가 검증. |
| → 지표 체계(MSE/PSNR/SSIM/LPIPS/CIDR/BRISQUE)와 CIDR 정의를 이 논문에서 채택. |

---

## 2. 왜 우리는 규모를 크게 못 키우나 — 계산비용의 구조적 차이

선행연구(그룹 A)가 이미지당 **11~90초**로 끝나는 이유는 두 가지:
- **작은 모델**: SD v1.5의 UNet ~860M 파라미터
- **일부는 학습된 범용 보호기**(TAFIM/IDProtector 등)라 배포 시 forward 1회

반면 **우리 설정은 근본적으로 더 비쌈:**

| 요인 | 선행연구(그룹 A) | 우리 |
|---|---|---|
| 공격 대상 모델 크기 | ~860M (SD UNet) | **20B (Qwen transformer)** — 20~25배 |
| 처리 해상도 | 512px | **1024px 네이티브** (리사이즈 시 공격 파괴됨) |
| 방법 | 이미지별 최적화 or 학습된 보호기 | **이미지별 CW 최적화** (150~600 스텝 × 이진탐색) |
| 인코더 종류 | 1종 | **2종**(Qwen VAE + FLUX VAE), 각각 화이트박스 공격 |

**실측 이미지당 비용 (우리):**
- Qwen VAE CW 공격: ~4분 (STEPS 150) ~ 13분 (STEPS 600)
- FLUX VAE CW 공격: ~8분 (수렴이 Qwen보다 5배 느려 STEPS 600 필요)
- 헤드스왑 1회: Qwen ~2~5분, OmniGen2 ~110초

**크로스모델(4모델) 실험의 소스 1장당 총비용 추산:**
```
공격 2종(Qwen VAE + FLUX VAE)      ~12분
+ 4모델 × (clean 스왑 + 보호 스왑)  ~26분
= 소스 1장당 약 38분
```
→ **30장 ≈ 19 GPU-시간, 89장 ≈ 56 GPU-시간.** 2대로 나눠도 1~3일.
선행연구가 초 단위로 60장을 하는 것과, 우리가 분 단위로 30~89장을 하는 것은 **동일한 실험 예산**입니다.

---

## 3. 규모별 권장 (우리 실험)

| 실험 | 권장 규모 | 근거 |
|---|---|---|
| **단일모델 본 실험 (Qwen2511)** | **89장** (완료) | 그룹 A 최대치(PhotoGuard 60)를 상회. 이미 확보 |
| **크로스모델 (4모델)** | **30~50장** | 그룹 A(42~60)와 정합. 4모델×스왑 비용 고려 시 현실적 상한 |
| 하이퍼파라미터 스윕 (TAU/STEPS/KAPPA) | 20장 | 스윕은 곡선 추세만 보면 되므로 소표본으로 충분 |

---

## 4. 추가 제약 — CIDR 신뢰성이 "유효 표본"을 줄인다

CIDR = 1 − (1 − ISM_clean)/(1 − ISM_prot) 는 **모델이 원본을 애초에 재현할 때만** 의미가 있음.
모델이 보호 없이도 원본을 못 닮게 만드는 얼굴(ISM_clean 낮음)은 "보호할 대상"이 없어 CIDR이 깨짐.

**실측 근거:**
- Qwen 89장: clean ISM 중앙값 0.61이지만, **9장은 ISM_clean<0.30** (보호 이전에 이미 안 닮음)
  → 이 9장 제외한 **80장 기준** 진짜 보호율 60%, 신뢰 CIDR 0.482
- OmniGen2는 헤드스왑 자체가 약함: 파일럿에서 clean ISM이 00082=0.36, 00017=0.17
  → **FFHQ 소스 상당수가 OmniGen2에서 ISM_clean<0.30**일 것으로 예상

**시사점**: 모델마다 "제대로 재현되는 소스"만 남기면 유효 표본이 명목보다 작아짐.
따라서 명목 규모를 넉넉히(30~50) 잡아, 필터링 후에도 충분한 유효 표본을 확보해야 함.
보고 시 **"기저 ISM_clean≥0.30 소스 기준 N=xx"**를 명시하는 것이 정직하고 지표도 안정적.

---

## 4-2. "표준 벤치마크 데이터셋이 없나?" → 아니오, CelebA-HQ가 사실상 표준

PhotoGuard가 데이터셋을 안 밝힌 건 **예외**(2023년 초기·비형식적). 이 분야는 얼굴 데이터셋으로 수렴해 있음.
우리가 따르는 **Baek et al. 벤치마크 논문의 Table 6("선행연구가 쓴 데이터셋" 정리)** — 원문 그대로:

| 데이터셋 | 사용 논문 |
|---|---|
| CelebA | Ruiz 2020, Wang 2022, Huang 2022, Qiao 2024, Tang 2024, Qu 2024 |
| **CelebA-HQ** (최다) | Aneja 2022, Van Le 2023(Anti-DreamBooth), Shim&Yoon 2025, Lee 2025(SCOL), Wang 2025a, Jeong 2025(FaceShield), Wang 2025b(NullSwap) |
| CelebAMask-HQ | Qu 2025 |
| LFW | Huang 2022, Qiao 2024, Qu 2024, Wang 2025b, Qu 2025 |
| VGGFace2 | Van Le 2023, Zhang 2024 |
| VGGFace2-HQ | Aneja 2022, Jeong 2025, Lee 2025 |
| CASIA-WebFace | Zhang 2024 |
| **FFHQ** (우리가 쓰는 것) | Aneja 2022(TAFIM), Qu 2024, Qu 2025 |
| Film100 | Huang 2022 |
| FaceScrub | Dong 2023 |

→ **CelebA-HQ가 압도적 표준**, 그 다음 VGGFace2-HQ·LFW·FFHQ. **우리 FFHQ 선택은 표준 범위 안**이고,
Baek 벤치마크도 CelebA-HQ(주) + FFHQ + VGGFace2-HQ를 씀. "데이터셋이 없다"가 아니라 **PhotoGuard만 안 밝힌 것**.

## 4-3. 데이터셋 "규모"는 방법론이 가른다 (핵심 통찰)

같은 분야라도 규모가 42장~30,000장으로 갈리는데, 이유는 **방법론**임:

| 방법론 | 이미지당 비용 | 데이터셋 규모 | 예시 |
|---|---|---|---|
| **이미지별 최적화** (우리) | 비쌈 (초~분/장) | **작음 (42~200)** | PhotoGuard 60, DiffusionGuard 42, Anti-DreamBooth 50id, HAAD 200 |
| **학습된 보호기 네트워크** | 학습 후 forward 1회 | **큼 (수천~전체)** | NullSwap(CelebA-HQ 전체 split), SCOL(model-based), TAFIM(FFHQ 5000/1000), IDProtector(학습 인코더) |

**NullSwap이 CelebA-HQ 3만 장을 쓰는 건 우리보다 우수해서가 아니라 방법론이 다르기 때문** — 네트워크를
한 번 학습시켜두면 이미지당 forward 1회라 데이터셋을 통째로 돌릴 수 있음. 우리는 이미지별 CW 최적화라
근본적으로 소규모일 수밖에 없음. **"우리와 같은 이미지별 최적화 계열은 전부 42~200장"** — 이게 정확한 비교군.

## 4-4. ⭐ 엄격한 동종 비교군 (우리 방법론과 진짜 같은 논문만)

우리 조건: ① **이미지별 최적화** ② **VAE 인코더/latent 경로 공격** ③ **ArcFace/ID임베딩 공격 아님**
④ diffusion 편집 방어. 이 4조건을 모두 만족해야 진짜 비교 대상.

### ✅ 동종 (진짜 비교군) — 공격 대상 모델 포함
| 논문 | 공격 지점 | 데이터셋 | 규모 | 공격 대상 모델 | 파라미터 |
|---|---|---|---|---|---|
| **PhotoGuard** (ICML'23) | VAE 인코더 | 미상(커스텀) | **60** | Stable Diffusion v1.5 | ~860M |
| **DiffusionGuard** (ICLR'25) | UNet 초기스텝 | 자체 벤치 | **42** | SD v1.5 인페인팅(+v2.0 전이) | ~860M |
| **EditShield** (ECCV'24) | **VAE latent shift** | 합성+MagicBrush | 3000* | InstructPix2Pix(SD1.5 기반) | ~860M |
| **Anti-Diffusion**(편집) ('25) | VAE+UNet | CelebA-HQ/VGGFace2 | **50쌍** | SD v1.4/v1.5/v2.1 | ~860M |
| **HAAD** ('25) | UNet h-space | CelebA-HQ | **200** (10명×20) | SD (DreamBooth) | ~860M |
| **Mist** ('23) | VAE 인코더+denoiser | WikiArt+CelebA | ~수백 | Stable Diffusion v1.4 | ~860M |
| **우리** | **VAE 인코더(얼굴 latent)** | **FFHQ** | **89** | **Qwen-Image-Edit-2511 (+BFS Head V5 LoRA)** | **20B** |

*EditShield 3000장은 (a) SD1.5(860M) 저비용 + (b) 범용 perturbation 모드라 가능한 예외.
순수 이미지별(범용 없음) 계열은 **42~200장**에 밀집.

**핵심**: 모든 선행 동종 연구가 **~860M SD 계열**을 공격. 우리만 **20B (약 23배)** 모델을 공격 →
"작은 모델을 초 단위로 42~200장" vs "23배 큰 모델을 분 단위로 89장"은 동일하거나 더 큰 실험 예산.

### ❌ 제외 (ArcFace/ID임베딩 공격 — 메커니즘 다름)
| 논문 | 실제 공격 대상 |
|---|---|
| **NullSwap** (ICCV'25) | **ID 임베딩을 null 상태로** — 얼굴인식 벡터 공격 (§B.1 "shift the source identity vector toward a null or invalid state") |
| **SCOL** (ACM MM'25) | **latent identity inversion** — 신원 벡터 조작 |
| FaceShield / Anti-Forgery | ID Loss 기반 (얼굴인식) |

→ 이들은 데이터셋이 커도(NullSwap CelebA-HQ 3만) **공격 지점이 ArcFace라 우리와 무관**. 비교표에서 뺌.

## 4-5. 데이터셋 최종 결정

**결정: FFHQ, 단일모델 본 실험 N=89(→100 반올림 권장), 크로스모델 N=30~50**

근거:
1. **데이터셋 = FFHQ** — 표준(TAFIM·Qu 2024/2025가 사용, Baek 벤치마크도 부록에서 사용). **1024px 네이티브**라
   우리 방법(해상도 정확일치 필수)에 맞고, 이미 89장 마스크·파이프라인 구축 완료. CelebA-HQ로 바꾸면 전부 재작업.
2. **N=89~100** — 동종 비교군 42~200의 중앙, PhotoGuard(60)·DiffusionGuard(42) 상회.
3. **크로스모델 30~50** — 4모델×스왑 비용 + CIDR 유효표본 필터링 감안.
4. (선택) **일반화 검증용 2번째 데이터셋** — Baek 벤치마크처럼 VGGFace2-HQ 소량(30장)을 부록용으로 추가하면
   "단일 데이터셋 과적합 아님"을 보일 수 있음. VGGFace2-HQ는 이미 서버에 있고 FFHQ보다 pose/조명 다양성 6배.

## 5. 교수님께 드릴 한 줄 요약

> "동일 위협모델의 선행연구(PhotoGuard 60장, DiffusionGuard 42장) 대비 우리 단일모델 실험은
> 89장으로 더 많이 다뤘습니다. 우리는 그 논문들이 쓴 ~860M 모델의 20배가 넘는 20B 모델을,
> 그것도 1024px 네이티브 해상도에서 이미지별로 최적화하기 때문에 이미지당 수 분이 걸립니다.
> 크로스모델 확장(4모델)은 스왑 비용을 감안해 30~50장으로 설정했으며, 이는 선행연구 범위와
> 정합적입니다. 또한 CIDR 지표 특성상 각 모델이 원본을 실제로 재현하는 소스만 유효하므로,
> 명목 표본을 넉넉히 두고 필터링 후 유효 표본을 함께 보고합니다."

---

## 출처 — 논문별 정확한 섹션 + 원문 인용 (교수님 확인용)

### PhotoGuard — arXiv 2302.06588 (ICML 2023) → **60장**
- **위치**: §4.2 "Quantitative Results", 소절 "Image quality metrics"
- **원문**: *"we generate **60 different edits** of a variety of images using different prompts,
  and then compute several metrics capturing the similarity between resulting edits of immunized
  versus non-immunized images"*
- **Table 6 캡션**: *"Confidence intervals denote one standard deviation over **60 images**."*
- **Fig 7 캡션**: *"Error bars denote the interquartile range (IQR) over **60 runs**."*

### DiffusionGuard — arXiv 2410.05694 (ICLR 2025) → **42장**
- **위치**: §4.1 "InpaintGuardBench: Inpainting-specialized protection benchmark", 소절 "Benchmark dataset"
- **원문**: *"Our benchmark, named InpaintGuardBench, consists of **42 images**, each associated with
  five unique masks."* / *"**42 images**, divided into three categories: **32 celebrity portraits,
  5 inanimate objects, and 5 animals**."*
- **런타임 근거**: §4.3 "Comparison under resource-restricted scenarios" —
  *"our method with compute budget of **11 seconds** achieves a similar PSNR of PhotoGuard at **90 seconds**."*

### Anti-DreamBooth — arXiv 2303.15433 (ICCV 2023) → **50 identity × 12장**
- **위치**: §5.1 "Experimental setup", 소절 "Datasets"
- **원문**: *"we choose **50 identities for each dataset**. For each subject in these datasets, we use
  the first **12 images** and divide them into three subsets, including the reference clean image set,
  the target protecting set, and an extra clean image set... **Each mentioned subset has 4 images**
  with diverse conditions."*
- ※ (앞서 8장으로 잘못 적었던 것 → 실제 **12장**, 4장씩 3세트로 정정)

### Anti-Diffusion — arXiv 2503.05595 → **튜닝 100 identity / 편집 50쌍**
- **위치**: "Experiment" 섹션 → "Implementation Details" → "Datasets" 문단
- **원문(튜닝)**: *"we conduct experiments using the **100 unique identifiers (IDs)** gathered from
  VGGFace2 and CelebA-HQ datasets"*
- **원문(편집, 우리와 가장 유사)**: *"Defense-Edit dataset comprises a total of **50 pairs** of images
  and prompts, including 30 pairs collected from CelebA-HQ, VGGFace2, TEdBench, and 20 pairs generated from SD"*

### HAAD — arXiv 2507.17554 → **200장 (10명 × 20장)**
- **위치**: §4.1 "Experimental Setup"
- **원문**: *"For CelebA-HQ, we select **200 images, corresponding to 10 persons (20 images per person)**,
  ensuring diversity in terms of gender, ethnicity and age. Similarly, for WikiArt, we choose 200 paintings
  from 10 artists (20 paintings per artist)."*

### 우리가 따르는 평가 프로토콜 — Baek et al., ICML 2026
- **위치**: §4.1 "Evaluation Datasets and Algorithms", 소절 "Standard Dataset"
- **원문**: *"We utilize the **CelebA-HQ** dataset as our primary benchmark... all images are resized to a
  resolution of **256×256**... we additionally conduct experiments on **FFHQ and VGGFace2-HQ** in
  Appendix B.3 and B.4"*
- ⚠️ **정확한 이미지 수(N)는 논문 본문에 명시되어 있지 않음** (데이터셋 종류만 기술). 선행연구별 사용
  데이터셋 목록은 이 논문 Appendix B.1 Table 6에 정리됨. → 우리가 이 프로토콜의 지표 체계
  (MSE/PSNR/SSIM/LPIPS/CIDR/BRISQUE)와 CIDR 정의만 채택.
- CIDR 정의: 이 논문 §4.2 "Multi-Dimensional Evaluation Metrics" Eq.(2), 상세는 Appendix A.3.
- ID Loss 정의(CIDR의 기반): Appendix A.3 Eq.(18).
