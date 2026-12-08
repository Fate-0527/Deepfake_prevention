# 본 실험 계획 (FaceShield 프로토콜 기반)

- 작성: 2026-08-17
- 상태: **계획 확정 대기** (미결 쟁점 3건, §8 참조)
- 관리 주체: 이 파일을 단일 진실 원천으로 삼고, 단계 완료 시마다 §9 진행표를 갱신한다.

---

## 1. 목적

| | 내용 | 산출물 |
|---|---|---|
| **목적 1** | 타겟 이미지에 소스 이미지의 얼굴을 swap | clean 합성 결과 (방어 없음, 기준선) |
| **목적 2** | 소스 이미지에 노이즈를 넣어 swap 방어 | protected 합성 결과 (우리 방법 적용) |

목적 1은 목적 2의 기준선이다. CIDR 계산에 clean ISM이 필요하므로 반드시 선행한다.

---

## 2. 방어 기법 (확정)

λ 스윕(N=17, 2026-08-17)으로 확정된 손실함수를 사용한다.

```
min ‖δ‖₂²  +  c · [ λ_vae · h(s_vae − τ_vae) + λ_id · h(s_id − τ_arc) ]

λ_vae : λ_id = 1 : 1
τ_vae  = 0.10
τ_arc  = −0.50
s_id   = max( IR-SE-101_[-1,1] , glint360k_r100 , w600k_r50 )   ← 3항 max 병합
                                                     ID_MODE=irse_g360_r50
h(z)   = max(z, −κ),  κ = 0.05
c      = 이진탐색 (BSEARCH=3)
xp     = 0.5(tanh(w)+1)   tanh-box 파라미터화
EOT    = 랜덤 리사이즈 왕복, K=4, EOT_MIN=0.25
STEPS  = 200
```

`attack_ensemble.py` 기본값에 반영 완료 (2026-08-17).

**확정 근거 (2026-08-29 절제 실험으로 전면 개정)**

이전 `max( glintr100, IR-SE-101, FaceNet )` 구성은 **폐기**했다.
`glintr100`(antelopev2)은 **ISM/CIDR 채점에 쓰는 바로 그 인코더**여서, 그 구성의 모든 수치는
자기가 최적화한 인코더로 채점한 값이었다(평가 인코더 누수). 현 구성에는 포함되지 않는다.

절제표 (N=17, CIDR) — G2=2항, G3a=w600k 제거, G3b=**확정**, G4=4항

| 모델 | 담당 항 | clean | G2 | G3a | **G3b** | G4 |
|---|---|---|---|---|---|---|
| SimSwap | IRSE[-1,1] | 0.459 | +0.550 | +0.575 | +0.554 | +0.569 |
| DiffFace | IRSE_ImageNet | 0.446 | +0.445 | +0.485 | +0.473 | +0.494 |
| DiffSwap | glint360k | 0.342 | +0.162 | +0.257 | +0.272 | +0.277 |
| Face-Adapter | glint360k | 0.516 | +0.225 | +0.304 | +0.351 | +0.349 |
| inswapper | w600k_r50 | 0.875 | +0.632 | +0.790 | +0.846 | +0.839 |
| IP-Adapter | w600k_r50 | 0.632 | +0.310 | +0.497 | +0.587 | +0.579 |
| UniFace | 없음(전이) | 0.549 | +0.231 | +0.273 | +0.314 | +0.319 |
| **평균** | | | +0.365 | +0.455 | **+0.485** | +0.489 |

예산: L2 11198 / 11320 / **11555** / 11615, PSNR 32.33 / 32.23 / **32.06** / 32.00

- **G3b 채택**: G4 보다 0.5% 적은 섭동으로 평균 −0.004 (동률)
- **w600k_r50 필수**: 제거 시 inswapper −0.056, IP-Adapter −0.090
- **IRSE 2번째 전처리 불필요**: SimSwap 과 동일 가중치라 IRSE 항 1개로 DiffFace 도 +0.473 유지
- 원리: **같은 가중치의 다른 전처리는 통합 가능, 다른 가중치는 통합 불가**
- DLW 기각 (예산매칭 시 max 와 동일), FaceNet 제외 (유일 이득이 라인업 밖 UniFace 하나)

---

## 3. 데이터셋 및 샘플링

### 3.1 CelebA-HQ
- 원본: `/data2/FaceDataset/CelebA_HQ/1024/` — **30,000장 확인**
- 추출: **200장** → 소스 100 / 타겟 100 (중복 없음)
- 프레이밍 검증 완료: 얼굴/프레임 비율 w≈0.50, h≈0.65~0.77
  → 검증된 타겟 `m1.5.png`(0.49 / 0.66)와 동일 → **10개 모델 전부 호환 예상, 별도 가공 불필요**

### 3.2 VGGFace2
- **HQ 사용 권장**: `/data2/FaceDataset/VGGFace2-HQ/images/VGGface2_None_norm_512_true_bygfpgan/`
  - 873 인물, 512px, 프레이밍 w≈0.50~0.53
  - 원본 `/data2/FaceDataset/VGGFace2/` 은 9,131 인물(train 8,631 + test 500)이나 **저해상도(~224px)** 라 전 모델 성능을 왜곡
- 추출: **200 인물** → 소스 100 / 타겟 100 (인물 중복 없음, 인물당 1장)
- **품질 필터 필수**: 샘플 확인 중 검출 실패 1건, 얼굴 비율 0.05 이상치 1건 발견
  - 필터 조건: 얼굴 검출 성공 ∧ 0.35 ≤ 얼굴폭/이미지폭 ≤ 0.70 ∧ 검출 얼굴 1개

### 3.3 페어링
- 소스 i ↔ 타겟 i **1:1 고정 페어링** (100쌍)
- 난수 시드 고정, 페어 목록을 `pairs_celebahq.csv` / `pairs_vggface2.csv` 로 저장하여 전 모델·전 조건이 동일 페어 사용

> **중요**: 기존 실험은 소스 200장에 **단일 타겟**(m1.5.png)을 공유했다. 본 실험은 100쌍 페어링이므로 **모든 러너를 페어 입력 방식으로 수정**해야 한다 (§7 Stage 0).

---

## 4. 합성 모델 (10종)

| 그룹 | 모델 | 위치 | 상태 |
|---|---|---|---|
| GAN | SimSwap | 로컬 | ✅ 검증됨 |
| GAN | ~~InfoSwap~~ → **UniFace** | 로컬 `facefusion/.assets/models/uniface_256.onnx` | ✅ 대체 확정 (InfoSwap 가중치 확보 불가) |
| GAN | BlendFace (BlendSwap) | 로컬 `BlendFace/` | ✅ 검증됨 (`blendswap.pth`) |
| Diffusion | DiffSwap | 로컬 | ✅ 검증됨 |
| Diffusion | DiffFace | 로컬 | ✅ 검증됨 |
| Diffusion | InstantID | 로컬 | ✅ 검증됨 (numpy<2 고정 필요) |
| VAE | Qwen2509 | Blackwell | ✅ 검증됨 |
| VAE | Qwen2511 | Blackwell | ✅ 검증됨 |
| VAE | Flux Klein-4B | Blackwell | ✅ 검증됨 |
| VAE | Flux Klein-9B | Blackwell | ✅ 검증됨 |

### 러너 위치
- 로컬: `swap_runners/swap_{simswap,blendswap,diffswap,instantid}.py`, DiffFace는 `swap_dfface.sh`
- Blackwell: `/tmp/klein_swap.py`, `/tmp/qwen_batch_lora.py` (저장소 백업: `swap_runners/`)
- ⚠️ Blackwell `/tmp`는 정리될 수 있음 → 매 단계 시작 전 존재 확인, 없으면 `swap_runners/`에서 재배포

---

## 5. 지표

| 지표 | 정의 | 용도 |
|---|---|---|
| **ISM** | ArcFace(antelopev2 glintr100) 코사인(소스 얼굴, 합성 결과) | 신원 전이 정도 |
| **CIDR** | `1 − (1−ISM_clean)/(1−ISM_prot)` | 방어 효과 (주 지표) |
| PSNR / SSIM / L∞ | 원본 소스 vs 보호 소스 | 은닉성 |
| 성공률 | 두 제약 동시 충족 비율 | 방어 신뢰성 |

- 검정: 이미지별 대응표본 t-검정, 모델 6개 이상 비교 시 Bonferroni 보정 병기
- **주의**: 공격 실패 시 δ=0(원본)이 저장되므로, 은닉성 집계는 **성공분만**으로 계산할 것

---

## 6. 실험 규모

### 조건 4종 (비교방어군 포함 확정)

| 조건 | 내용 | 보호본 생성 |
|---|---|---|
| **clean** | 방어 없음 (목적 1, 기준선) | — |
| **ours** | 우리 방법 (λ 1:1, 3인코더) | 200 |
| **dfrap** | DF-RAP | 200 |
| **faceshield** | FaceShield | 200 |

| 항목 | 수량 |
|---|---|
| 보호 이미지 생성 | 2 데이터셋 × 100 소스 × 3 방어 = **600회** |
| 합성 | 2 데이터셋 × 100쌍 × 10모델 × 4조건 = **8,000회** |

### 예상 소요

| 자원 | 작업 | 시간 |
|---|---|---|
| Blackwell | 공격 ours 200회 (~6분/장) | ~20h |
| 로컬 | dfrap + faceshield 400회 | ~5h |
| Blackwell | Qwen2509+2511 (각 800회, ~2분) | **~53h** |
| Blackwell | Klein 4B+9B (각 800회, ~7초) | ~3h |
| **Blackwell 소계** | | **~76h** |
| 로컬 2GPU | DiffFace (800회, ~4분, 2분할) | ~27h |
| 로컬 2GPU | UniFace/SimSwap/BlendSwap/DiffSwap/InstantID | ~13h |
| **로컬 소계** (병렬) | | **~40h** |

**총 벽시계 ~76시간 (약 3.5일)**. Qwen 2종(53h)이 최대 병목.

> Qwen 병목 완화 검토 항목: 배치 추론 가능 여부, 로컬 GPU에서 Qwen 실행 가능 여부(현재 sm_86/90 제약으로 불가 판단). 불가 시 순차 실행 감수.

---

## 7. 실행 단계

### Stage 0 — 준비 (필수 선행)
1. 페어 러너 개조: 모든 러너가 `PAIRS_CSV`(source_path,target_path,pair_id)를 받도록 수정
2. 데이터 샘플링: 품질 필터 적용 후 `pairs_*.csv` 생성, 시드 고정
3. Blackwell 러너·자산 존재 확인 및 재배포

### Stage 1 — 호환성 파일럿 (10모델 × 3쌍, 각 데이터셋)
- 목적: 100쌍 본실행 전에 붕괴 모델 조기 발견 (과거 타겟 프레이밍으로 SimSwap/DiffFace/DiffSwap 붕괴 이력)
- 판정: 결과 이미지에서 얼굴 검출 성공 ∧ ISM_clean > 0.2
- 실패 시 해당 모델 전처리 조정 후 재시도

### Stage 2 — 목적 1: clean 합성 (2,000회)
- 로컬 5모델 / Blackwell 4모델 병렬
- 산출: `main_exp/clean/{dataset}/{model}/{pair_id}.png`

### Stage 3 — 보호 이미지 생성 (200회)
- 확정 손실함수, Blackwell
- 산출: `main_exp/protected/{dataset}/{source_id}.png` + `.json`(s_vae, s_id, L2, L∞, success)

### Stage 4 — 목적 2: protected 합성 (2,000회)
- Stage 2와 동일 페어·동일 타겟, 소스만 보호본으로 교체
- 산출: `main_exp/protected_swap/{dataset}/{model}/{pair_id}.png`

### Stage 5 — 집계
- ISM/CIDR/PSNR/SSIM, 모델별·데이터셋별 표
- 대응표본 검정, 그리드 이미지(원본/보호본/원본합성/보호본합성)

---

## 8. 결정 사항 (2026-08-17 확정)

| 쟁점 | 결정 |
|---|---|
| InfoSwap 가중치 확보 불가 | **UniFace로 대체** |
| VGGFace2 원본 vs HQ | **VGGFace2-HQ 사용** (873인물 중 200명, 512px). 논문 표기도 "VGGFace2-HQ" |
| 비교 방어군 | **본 실험에 포함** (DF-RAP, FaceShield) |

### 유의사항
- UniFace는 신원 인코더가 ONNX 그래프에 내장되어 외부 임베딩을 받지 않는다. 우리 방어에 가장 강한 모델이며(사전 실험 N=19에서 ISM 0.318로 유일하게 임계 0.30 미달), 이는 논문에 한계로 명시한다.
- FaceShield의 identity loss는 SimSwap과 **동일한 IR-SE-101 가중치**(sha256 `52ea5ce…`)를 사용한다. 따라서 FaceShield의 SimSwap 결과는 white-box이며, 비교표 각주에 명시해야 공정하다.

---

## 9. 진행 현황

| Stage | 내용 | 상태 | 완료일 |
|---|---|---|---|
| 0 | 페어 러너 개조 + 샘플링 | ⬜ 대기 | |
| 1 | 호환성 파일럿 | ⬜ 대기 | |
| 2 | 목적 1 clean 합성 (2,000) | ⬜ 대기 | |
| 3 | 보호 이미지 생성 (200) | ⬜ 대기 | |
| 4 | 목적 2 protected 합성 (2,000) | ⬜ 대기 | |
| 5 | 집계 및 표/그리드 | ⬜ 대기 | |

---

## 10. 알림

각 Stage 완료 및 오류 발생 시 `swap_runners/notify.py`로 메일 발송 (`<EMAIL>`).
자격증명은 `~/.claude_notify_creds` (권한 600, 저장소 외부).

---

## 11. 재발 방지 메모 (과거 실패에서)

- Blackwell `/tmp` 유실 → 러너·타겟은 항상 `swap_runners/`에 백업 유지
- `pkill -f <패턴>` 금지 (자기 셸까지 종료시킨 이력). PID 지정 `kill` 사용
- 소표본 판단 금지: N=3에서 유의해 보인 차이가 N=19에서 사라진 사례 2건
- 성능 비교 시 **섭동 예산 매칭** 필수. 예산이 다르면 전이 차이가 예산 효과로 오염됨
- UniFace ONNX는 CUDA 로드 실패로 CPU 폴백됨(libcudnn.so.9 부재). 전 조건 동일하므로 비교엔 무해하나 느림
