# 실험 계획 — 9 합성모델 × 5 방어 × 6지표 (CelebA-HQ)

작성 2026-08-05. 실측 속도 기반 산정.

## 0. 고정 사항

**데이터셋**: CelebA-HQ 성인 200장 (`sources_celebahq`, age 21~81, 단일 얼굴, 1024×1024, arcface latent 마스크 완비)
**타깃**: `qwen_edit_attack/data/target.jpg` 고정 (전 모델 통일)

**지표 6개**
| # | 지표 | 비교 대상 | 방향 |
|---|---|---|---|
| 1 | MSE | 원본 vs 보호본 | ↓ |
| 2 | LPIPS | 원본 vs 보호본 | ↓ |
| 3 | ISM | ArcFace(소스 원본) vs 합성출력 | ↓ |
| 4 | CIDR | 1 − (1−ISM_clean)/(1−ISM_prot) | ↑ |
| 5 | SSIM | 원본 vs 보호본 | ↑ |
| 6 | PSNR | 원본 vs 보호본 | ↑ |

→ 1·2·5·6 = 은닉성(방어별 1값), 3·4 = 방어력(방어 × 모델별)

**합성 모델 9개 — 확정 (2026-08-08)**

선정 기준: **신원 추출기(identity extractor)의 다양성** — ID-Eraser(§4.4)가 명시한 기준을 채택.
"방어가 특정 feature extractor에 의존하는가"를 시험할 수 있도록 구성.

| 범주 | 모델 | 신원 추출기 | 인용* | 자산 |
|---|---|---|---|---|
| GAN | **SimSwap** | IIM (ArcFace 계열) | 5/6편 | ✅ 정품 파이프라인 |
| GAN | **InfoSwap** | IIB (정보병목) | 3/6편 | ❌ **셋업 필요** |
| GAN | **UniFace** | 비ArcFace | 2/6편 | ✅ FaceFusion (다운로드 완료) |
| Diffusion | **DiffSwap** | IE (glint360k r100, 65.2M) | 3/6편 | ✅ diffswap.pth |
| Diffusion | **DiffFace** | ArcFace 가이던스 + 파싱/시선 | 2/6편 | ✅ Model.pt |
| Diffusion | **IP-Adapter** | CLIP 이미지 임베딩 어댑터 | 1/6편 | △ ip-adapter_sd15.bin 보유, **스왑 파이프라인 필요** |
| VAE | **Qwen 2511** | VAE latent (전용 인코더 없음) | 0/6편 | ✅ + BFS v5 LoRA |
| VAE | **Qwen 2509** | VAE latent (2511과 sha256 동일) | 0/6편 | ✅ + BFS v4 LoRA |
| VAE | **FLUX.2-klein-4B** | VAE latent (`AutoencoderKLFlux2`, 별도) | 0/6편 | ✅ Blackwell |

\* 인용 = FaceShield / DF-RAP / TAFIM / NullSwap / ID-Eraser / MyFaceIsMine 6편 중 평가된 횟수

**VAE 3종의 통제 구조**: Qwen2511↔2509 = VAE 동일(sha256), 생성기 상이 → 생성기 일반화 검증.
Qwen↔FLUX = VAE 상이 → 아키텍처 전이 검증.

**2차 확장 (1차 완료 후)**

| 범주 | 모델 | 자산 |
|---|---|---|
| GAN | E4S | ❌ (StyleGAN 인버전, 셋업 부담) |
| GAN | BlendFace | ✅ **이미 확보·검증됨** (CIDR 0.664) |
| GAN | FaceSwap | ❌ |
| Diffusion | REFace | ❌ |
| Diffusion | Face-Adapter | ❌ |
| Diffusion | InstantID | ✅ **이미 확보·검증됨** (CIDR 0.578) |

> Ghost도 셋업·검증 완료(CIDR 0.679)되어 있어 부록 활용 가능.

**⚠️ 벤치마크 비교 범위**

| 벤치마크 | 코드 | 취급 |
|---|---|---|
| FaceShield / DF-RAP / TAFIM | ✅ 공개 | **우리 프로토콜로 직접 재실행** (지표·데이터셋 통제) |
| NullSwap / ID-Eraser / MyFaceIsMine | ❌ 비공개 | **관련연구로만 인용** — 데이터셋(256 vs 1024)·타깃·지표가 달라 숫자 비교 불가 |

**방어 5개**
| 방어 | 자산 | 생성 비용(200장) |
|---|---|---|
| Ours τ=0.1 | `attack_2term.py` | ~8 h (3GPU) |
| Ours τ=0.2 | 동일 코드, τ만 변경 | ~6 h (제약 완화로 빠름) |
| FaceShield | `iccv25_faceshield` (**MTCNN 손실 ON** 필수) | ~35 min |
| DF-RAP | `DF_RAP` (**공식 정렬 공격**으로 수정 필요) | ~20 min |
| TAFIM | `TAFIM` (SimSwap용 학습 UNet 보유, feed-forward) | ~5 min |

---

## 1. 단계별 계획

### Phase 0 — 앙상블 손실 설계 + 파일럿 ✅ 거의 완료
- 2항 설계 확정: `min ‖δ‖² + c·[λ_v·h(s_vae−τ) + λ_a·h(s_arc−τ)]`
- netArc 항 제거(정품 SimSwap 전이 실패 확인) → L2 48→44 감소
- 파일럿 8장 완료

### Phase 1 — 가중치 결정 (진행 중)
- 스윕 5설정 × 8장: λ_v:λ_a = 1:0, 1:0.5, 1:1, 0.5:1, 0:1
- 은닉성 완료(아래), **남은 것: 설정별 Qwen+InstantID 스왑 → ISM/CIDR 트레이드오프**
- 비용: Qwen 40장 ≈ 2.5 h + InstantID 40장 ≈ 10 min

| λ_v:λ_a | PSNR | SSIM | L2 |
|---|---|---|---|
| 1:0 | 33.86 | 0.846 | 40.4 |
| 1:0.5 | 33.35 | 0.838 | 42.8 |
| 1:1 | 33.21 | 0.834 | 44.0 |
| 0.5:1 | 32.84 | 0.825 | 46.5 |
| 0:1 | 실행중 | | |

### Phase 2 — 모델 셋업 + 속도 파일럿
1. **Ghost / BlendFace** repo+weights 확보, 1장 스왑 검증
2. **DiffSwap / DiffFace / FLUX klein** 각 1장 파일럿 → **실제 속도 측정**(현재 미지, 계획의 최대 불확실성)
3. **DF-RAP 공식 정렬 공격**으로 수정 (현 간이판은 무효)
4. **TAFIM** 추론 경로 검증
5. Blackwell에 200장 소스/마스크 동기화

### Phase 3 — 방어 노이즈 생성 (200장 × 5방어)
- Ours τ0.1, τ0.2: 3-GPU 병렬 ≈ 14 h
- FaceShield / DF-RAP / TAFIM: ≈ 1 h
- **소계 ≈ 15 h**

### Phase 4 — 합성 (9모델 × 6세트 × 200 = 10,800 스왑)
| 모델 | 속도(추정) | 1,200장 소요 |
|---|---|---|
| SimSwap | 10 s | 3.3 h |
| Ghost | ~10 s | 3.3 h |
| BlendFace | ~10 s | 3.3 h |
| InstantID | 15 s | 5 h |
| DiffSwap | ~25 s ⚠️미측정 | ~8 h |
| DiffFace | ~1–3 min ⚠️미측정 | **20–60 h** |
| Qwen 2511 | 1.5 min (BW) | 30 h |
| Qwen 2509 | 1.5 min (BW) | 30 h |
| FLUX klein | ~1 min ⚠️미측정 | ~20 h |
| **소계** | | **≈ 120–160 GPU시간** |

### Phase 5 — 지표 집계 + 표/그리드
- 은닉성 4지표(방어 5개) + ISM/CIDR (5방어 × 9모델 = 45칸)
- ISM은 antelopev2 CPU ~1 s/장 → 10,800장 ≈ 3 h (병렬화 가능)

---

## 2. 총 비용 및 일정

| 항목 | GPU시간 |
|---|---|
| Phase 1 스윕 평가 | ~3 h |
| Phase 2 셋업·파일럿 | ~5 h |
| Phase 3 노이즈 생성 | ~15 h |
| Phase 4 합성 | 120–160 h |
| Phase 5 지표 | ~3 h |
| **합계** | **≈ 145–185 GPU시간** |

3-GPU(로컬 A6000×2 + Blackwell) 병렬 시 **실시간 약 2.5~4일** (셋업/디버깅 포함 시 ~1주).

---

## 3. 확정 규모 — **옵션 A: 전량 200장** (2026-08-05 결정)

> 9개 모델 모두 200장. Ghost·BlendFace도 셋업하여 GAN 3개 전부 확보.
> Phase 4 = 120–160 GPU시간, 전체 실시간 ~1주.

### (참고) 검토했던 축소 옵션

Phase 4가 전체의 85%를 차지하며, 그 중 **DiffFace·Qwen×2·FLUX 4개 모델이 대부분**입니다.

| 옵션 | 내용 | Phase 4 소요 |
|---|---|---|
| **A. 전량 200** | 9모델 모두 200장 | 120–160 h |
| **B. 계층 N** (권장) | 빠른 5개(SimSwap/Ghost/BlendFace/InstantID/DiffSwap) **200장**, 느린 4개(DiffFace/Qwen2511/Qwen2509/FLUX) **60장** | **40–55 h** |
| **C. 균일 100** | 9모델 모두 100장 | 60–80 h |

옵션 B는 논문에서 흔한 구성(주 실험 200 + 고비용 모델 서브셋)이며, 계열별 대표성은 유지됩니다.

---

## 4. 진행 순서 (의존성)

```
Phase 1 (가중치 결정)  ─┐
Phase 2 (모델 셋업)    ─┴→ Phase 3 (노이즈 200×5) → Phase 4 (합성) → Phase 5 (지표)
```
Phase 1과 2는 **병렬 가능** (서로 다른 GPU/자원).
