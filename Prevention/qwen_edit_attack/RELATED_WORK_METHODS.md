# 동종 선행연구 방법론 정리 (교수님 보고용)

> 작성 2026-07-26. 대상: VAE/latent/diffusion 경로를 이미지별로 공격하는 proactive defense 논문
> (ArcFace/ID임베딩 공격 계열 — NullSwap·SCOL 등 — 은 메커니즘이 달라 제외).
> 각 논문: **방어 대상 / 공격 지점 / 방법론(목적함수) / 노이즈 방식 / 기여** 순.

---

## 1. PhotoGuard (ICML 2023) — 이 분야의 시조

- **방어 대상**: Stable Diffusion v1.5의 **이미지 편집(img2img·인페인팅)** 악용. 단일 추론.
- **공격 지점**: 두 가지 제공
  - **Encoder Attack**: VAE 인코더 (저렴, 주력)
  - **Diffusion Attack**: 전체 diffusion 과정 (강하지만 비쌈 → "가장 큰 GPU에서도 메모리 문제", 몇 스텝만 우회)
- **방법론(목적함수)**:
  - Encoder: `min ‖E(x+δ) − z_targ‖²₂`  s.t. `‖δ‖∞ ≤ ε` — 인코더가 이미지를 "나쁜" 목표 latent로 매핑하게 함
  - Diffusion: `min ‖f(x+δ) − x_targ‖²₂` — 최종 출력을 목표 이미지로 밀어붙임 (targeted)
- **노이즈 방식**: L∞ 제약의 imperceptible perturbation. targeted(목표 latent/이미지 지정).
- **기여**: "immunization(면역화)" 개념 최초 제시 / 두 공격법 제안 / 정책적 요소(개발사 API 협력) 필요성 제기.
- **한계(저자 명시)**: crop·filter·purification에 취약 / 미래 모델 버전엔 무력.

## 2. DiffusionGuard (ICLR 2025) — 인페인팅 특화, 초기 스텝 공격

- **방어 대상**: **diffusion 인페인팅** 악용 (공격자가 마스크로 영역 지정 후 조작). 단일 추론.
- **공격 지점**: **UNet의 첫 denoising 스텝**(noise prediction). 전체 궤적 아님 → 단일 forward라 저렴.
- **방법론(목적함수)**: `δ = arg max ‖ε_θ(x_T; y, T, M, x_src+δ)‖²₂`
  — 첫 스텝의 noise 예측 크기를 **최대화**. 인페인팅은 첫 스텝에서 이미 얼굴·신원을 만들어내므로, 그걸 교란.
- **노이즈 방식**: L∞ 제약. + **mask-augmentation**: 공격자가 쓸 마스크를 모르므로, 마스크 경계를
  랜덤 변형·리샘플링해 여러 마스크에 강건한 perturbation을 최적화.
- **기여**: ① 초기스텝 공격 목적함수 ② mask-augmentation(마스크 불확실성 대응) ③ InpaintGuardBench
  (42장×5마스크×10프롬프트=2,100 태스크) ④ 11초로 PhotoGuard 90초와 동등 (8배 효율).

## 3. EditShield (ECCV 2024) — instruction 편집 방어, 우리와 가장 유사

- **방어 대상**: **instruction-guided 편집**(InstructPix2Pix). "이 사진을 ~하게 바꿔" 류. 단일 추론.
- **공격 지점**: **VAE 인코더 latent** (ArcFace 아님). 우리와 동일 경로.
- **방법론(목적함수)**: latent 표현을 원본에서 최대한 멀어지게 shift —
  `max` distance from original embedding. instruction-independent(어떤 지시문이든 무력화 목표).
- **노이즈 방식**: 이미지별 gradient 최적화 + **범용(universal) perturbation** 옵션(하나의 δ를 여러 이미지에 적용).
- **기여**: instruction 편집 방어를 처음 정식화 / instruction-독립 보호 / 범용 perturbation.
- **규모 주의**: 3000장 가능했던 건 SD1.5(860M) 저비용 + 범용 perturbation 덕분(우리와 상황 다름).

## 4. Anti-Diffusion (2025) — 튜닝+편집 모두 방어

- **방어 대상**: **튜닝(DreamBooth·LoRA)** + **편집(MasaCtrl·DiffEdit)** 둘 다. (다른 논문은 튜닝만)
- **공격 지점**: **UNet noise 예측 + cross-attention** (텍스트-이미지 결합부).
- **방법론(3단계 반복 프레임워크)**:
  1. **PT (Prompt Tuning)**: 텍스트 임베딩을 ℒ_LDM로 최적화 → 이미지 의미를 더 잘 대표 → 미지의 프롬프트에도 일반화
  2. **적대 노이즈 최적화(PGD)**: **ℒ_URL**(UNet Reverse Loss, 노이즈 오예측 유도) + **ℒ_SDL**(Semantic
     Disturbance Loss, cross-attention 맵을 0으로 → 의미 정렬 파괴)
  3. **UNet Update**: 공격자를 시뮬레이션(perturbed 이미지로 UNet 학습)해 강건성 확보
- **노이즈 방식**: PGD, `‖δ‖_p ≤ η`, **η=0.05**.
- **기여**: ① 튜닝+편집 통합 방어 ② PT 전략(프롬프트 일반화) ③ SDL(의미 교란) ④ Defense-Edit 데이터셋(편집 평가용).

## 5. HAAD (2025) — UNet 중간층(h-space) 직접 공격

- **방어 대상**: **few-shot 개인화(DreamBooth·Custom Diffusion)** 악용.
- **공격 지점**: **h-space** = UNet **중간블록의 deep feature**(고수준 의미). 타임스텝 간 균질·선형 성질.
- **방법론(목적함수)**: h-space에 국한한 재구성 손실 ℒ_LDM을 PGD로 **최대화** —
  `x^{t+1} = Π_η(x^t + α·sign(∇_x ℒ_LDM(x, W_h)))`
- **HAAD-KV 변형**: cross-attention의 **K,V 파라미터만** 교란 → 전체의 ~0.05% 파라미터로 더 강한 보호(효율적).
- **노이즈 방식**: L∞, **η=4/255**(우리와 동일 예산대), clip으로 제약. 인간 지각 연구로 비가시성 확인.
- **기여**: ① h-space 기반 공격 제안 ② HAAD-KV(저비용 고효율 변형) ③ 여러 정화(purification) 전략에 강건.

## 6. Mist (2023) — 의미+질감 손실 융합

- **방어 대상**: **Textual Inversion + DreamBooth + img2img(스타일 모방)** 3종.
- **공격 지점**: **VAE 인코더(질감) + denoiser(의미)** 둘 다.
- **방법론(목적함수, 융합)**: `w·‖ε − ε_θ(x'_t, t)‖²₂ − ‖E(y) − E(x+δ)‖₂`
  - **Semantic Loss**: diffusion 학습손실 최대화 → 이미지를 의미 공간 밖으로 밀어냄(denoiser 타겟)
  - **Textural Loss**: VAE latent 거리 `‖E(y)−E(x+δ)‖₂` (targeted, 목표 이미지 y)
  - 두 손실을 가중 결합, textural 항은 **빼서**(−) 제약으로 작용
- **노이즈 방식**: PGD, L∞, 스텝당 1/255, 총 **17/255**, 100 스텝.
- **기여**: 두 적대예제의 가중결합이 3시나리오에 강한 전이성 / 목표이미지 선택 민감성 규명 / 하이퍼파라미터·목표이미지 벤치 / 오픈소스.

---

## 7. 우리 연구 — 위 논문들과의 위치

| 축 | 선행연구 | 우리 |
|---|---|---|
| **방어 대상** | SD 편집/인페인팅/개인화 | **Qwen-Image-Edit-2511 헤드스왑** (전체 얼굴 교체) |
| **공격 대상 모델** | ~860M SD 계열 | **20B Qwen** (약 23배) |
| **공격 지점** | VAE 인코더 / UNet / h-space | **VAE 인코더의 얼굴영역 latent** (ArcFace 역워프 마스크로 국소화) |
| **목적함수** | 대부분 PGD(L∞, targeted 多) | **True CW-L2** (minimal-norm, untargeted): `min ‖δ‖²₂ + c·max(s−τ, −κ)` |
| **노이즈 방식** | L∞ 고정예산 | **CW: L2 최소화 + 이진탐색으로 c 자동조정** → 필요한 만큼만 |
| **강건성** | PhotoGuard 취약(저자 명시) | **EOT+DiffJPEG**로 재압축/리사이즈 강건성 확보 |

**우리 기여 포지셔닝 (초안)**:
1. PhotoGuard의 **Encoder Attack을 (a) 얼굴영역 국소화 (b) targeted→untargeted True CW-L2로 전환**
   → 같은 보호력에 더 적은 노이즈(minimal-norm), L∞ PGD 대비 우수 (측정: CW tau−0.3가 PGD eps16보다 강함)
2. 선행연구가 못 다룬 **20B급 최신 편집모델**로 확장 (PhotoGuard도 diffusion attack은 메모리로 포기 → 우리도 e2e 검증 후 인코더 공격 선택, 대칭)
3. **화질 붕괴 없는 benign-nullification** — BRISQUE tau 전 구간 평평(44→44), 논문들의 "화질붕괴로 보호" 함정 회피
4. **크로스모델 일반화** — 2 VAE 그룹(Qwen/FLUX) × coupled/decoupled 4모델로 인코더 통제 하 다운스트림 효과 분리

---

## 8. 위협모델 지형도 + 우리 novelty (2026-07-26 조사)

방어 연구는 입력 구조·대상 모델로 3범주. 우리는 **범주 3(빈 자리)**.

| 범주 | 입력 | 대상 모델 | 신원 경로 | 방어 공격지점 | 대표 논문 |
|---|---|---|---|---|---|
| **1. 단일이미지+프롬프트 편집** | 이미지 1 | 범용 편집기(SD img2img/인페인팅) | — | VAE/UNet/h-space | PhotoGuard, DiffusionGuard, EditShield, Anti-Diffusion, HAAD, Mist |
| **2. 2이미지 face-swap** | source+target 2 | **전용 스왑기**(SimSwap, DiffFace, DiffSwap, IP-Adapter) | **ArcFace→projector→attn** | ArcFace/attention/projector | FaceShield(ICCV'25), VoidFace, PhantomSeal, ID-Eraser, FaceSwapGuard |
| **3. 2이미지 범용편집기 스왑 (우리)** | body+head 2 | **범용 20B 편집기**(Qwen-Image-Edit+LoRA) | **VAE** (채널 ablation으로 규명) | **VAE 인코더 얼굴 latent** | **없음 — 우리가 처음** |

**FaceShield (ICCV'25) 상세** (범주2 대표, 확인용): DiffFace/DiffSwap/IP-Adapter/SimSwap 대상, source가
cross-attn의 K,V로 주입됨. 공격지점 = attention disruption + ArcFace/MTCNN(face feature extractor) + face
projector. **VAE 인코더는 공격 안 함**. 200 id × (source 100 + target 100). CelebA-HQ + VGGFace2-HQ.

**우리 novelty의 핵심 = 신원 경로 차이**:
- 전용 스왑기: source를 **ArcFace로 읽음** → ArcFace 공격이 통함 (그래서 범주2가 ArcFace를 침)
- Qwen-Image-Edit: source를 **VAE로 읽음** (6모델 채널 ablation으로 증명) → **ArcFace 공격 무효**
  (실측: cw_vae_arcface 실패 — Qwen이 glintr100 미사용). 따라서 **VAE 인코더 공격이 필수**.
- => "범용 diffusion 편집기를 face-swap에 악용하는 위협 + 그 VAE를 공격하는 방어"의 조합은 선행연구에 없음.

**주의(정직하게)**: "2이미지 face-swap 방어 자체가 없다"고 주장하면 안 됨 (범주2가 존재). 정확한 novelty는
**(범용 편집기 위협) × (VAE 인코더 공격) × (신원이 ArcFace 아닌 VAE로 흐름)** 의 조합.

## 8-2. ⚠️ 가장 가까운 선행연구 2편 (2026-07-26 추가조사) — novelty 정밀화 필수

두 논문이 gap을 좁힘. 각각 2조건씩만 만족 → 3조건 동시 만족은 여전히 우리뿐.

**① "My Face Is Mine, Not Yours" (arXiv 2505.15336)** — 가장 위험(face-swap + VAE latent 공격)
- 대상: DiffFace, Face Adapter, REFace, DiffSwap (**전용 스왑기**)
- 공격: **VAE latent perturb** (z_adv=z+δ) — VAE를 친다
- BUT 대상 모델이 **ArcFace로 신원 주입**(§3.2 "c extracted via ArcFace"), 목적함수도 **얼굴인식망 f 사용**
  (Eq.9 L_ID=1−cos(f(D(z_adv)),f(x))). CelebA-HQ **500장**.
- => face-swap ✅ / 범용편집기 ❌(전용스왑기, ArcFace) / 순수VAE목적함수 ❌(f=ArcFace)

**② Flux-Guard (arXiv 2606.17606)** — 범용편집기(FLUX) + VAE 공격
- 대상: **FLUX (범용 편집기)**, VAE/latent 공격, ArcFace 미사용
- BUT **single-image 편집**(텍스트로 얼굴 변형), face-swap 아님.
- => face-swap ❌ / 범용편집기 ✅ / 순수VAE ✅

**교집합 표 (3조건)**:
| 조건 | My Face Is Mine | Flux-Guard | 우리 |
|---|---|---|---|
| face-swap (2장) | ✅ | ❌ | ✅ |
| 범용 편집기(ArcFace 미사용) | ❌ | ✅ | ✅ |
| 순수 VAE 목적함수(얼굴인식망 無) | ❌ | ✅ | ✅ |

**정제된 novelty 문장 (교수님용, 반박 대비)**:
> "기존 face-swap 방어는 (VAE를 공격하더라도 — My Face Is Mine) 대상 모델이 ArcFace로 신원을 주입하는
> 전용 스왑기이고 목적함수도 얼굴인식망에 의존한다. 범용 편집기 VAE 방어(Flux-Guard)는 존재하나 단일
> 이미지 편집이다. 저희는 **ArcFace를 아예 안 쓰는 범용 편집기(Qwen)를 대상으로, 얼굴인식망 없이 순수
> VAE latent만으로 face-swap을 방어**하는 최초의 연구다."
- ⛔ 금지: "VAE 공격 face-swap 방어가 처음"(거짓, My Face Is Mine 존재). "이미지 2개 방어가 처음"(거짓, 범주2 존재).

## 8-3. SD1.5 공정비교 실험 (권장 논문 구조)
편집 벤치마크(PhotoGuard/DiffusionGuard)가 전부 SD1.5 기반 → 우리 CW-VAE 방법을 **SD1.5 단일이미지 편집**에
적용해 그들과 head-to-head. 역할 분담:
- **본 실험(기여)**: Qwen face-swap = 새 위협모델(범용편집기, ArcFace 없음)
- **공정비교**: SD1.5 편집에서 우리 CW-VAE vs PhotoGuard/DiffusionGuard = "방법 우수성"(같은 모델·벤치)
- => "기존 방법보다 우수(SD1.5)" + "기존 방법 불가능한 새 위협 대응(Qwen 20B)" 두 축 완성.
- 주의: SD1.5 편집은 단일이미지 task라 face-swap과 다름 → 역할을 명확히 구분해 서술.

## 출처 (전부 원문 §·인용 확인 완료)
- PhotoGuard: arXiv 2302.06588 §3(공격), §4.2(60장), §5(한계)
- DiffusionGuard: arXiv 2410.05694 §3.2(초기스텝), §3.3(mask-aug), §4.1(42장), §4.3(11초)
- EditShield: arXiv 2311.12066 (VAE latent shift, 2000+1000장)
- Anti-Diffusion: arXiv 2503.05595 (PT+URL+SDL, η=0.05, 100id/편집50쌍)
- HAAD: arXiv 2507.17554 §3.3(h-space PGD), §4.1(200장), η=4/255
- Mist: arXiv 2305.12683 §2.1(semantic+textural fused), 17/255, 100스텝
