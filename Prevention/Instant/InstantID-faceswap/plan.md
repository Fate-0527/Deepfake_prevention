# Plan: InstantID 기반 얼굴 합성에 대한 CW 스타일 보호 섭동(Protective Perturbation) 연구

> 본 문서는 Claude Code 등 코딩 에이전트가 단계별로 읽고 작업을 이어나갈 수 있도록 작성된 실험 계획서입니다.
> 연구 목적: 소스 얼굴 이미지를 보호하여, InstantID 기반 white-box 얼굴 합성 파이프라인이 이 이미지를 입력으로
> 사용할 때 출력이 "타겟과의 합성"이 아니라 "섭동 없는 소스 원본"으로 수렴하도록 만드는 적대적 보호 섭동을 생성한다.

---

## 0. 배경 요약 (이전 논의 정리)

- **위협 모델**: White-box. 공격(=방어 설계) 대상은 InstantID(IdentityNet ControlNet + IP-Adapter 디커플드 크로스 어텐션) 기반 얼굴 합성 파이프라인.
- **목표 함수 방향**: Untargeted("합성을 망가뜨리기만 함")가 아니라 **Targeted**("출력이 x_target = x_source(섭동 없는 원본 소스)로 수렴하도록 강제").
- **최적화 프레임워크**: PGD 하드 L∞ 프로젝션이 아니라 **Carlini & Wagner(CW) 스타일** — tanh 재매개변수화 + 마진 기반 손실 + 소프트 Lp 페널티 + c 이진탐색.
- **선행 연구 기반 설계 원칙** (앞서 조사한 문헌 검토 결과):
  - 병목 지점은 디노이저가 아니라 **인코더/임베딩**(Diff-Protect, arXiv:2311.12832) — 전체 디노이징 루프 역전파는 1순위 전략이 아님.
  - **크로스 어텐션 K/V 교란**이 비용 대비 효과가 가장 높은 표적(CAAT, FaceShield, HAAD-KV).
  - **ControlNet residual 직접 공격은 미발굴 영역** — IDProtector도 이를 우회하고 ArcFace 임베딩을 공격함. 본 연구에서도 IdentityNet에 입력되는 ArcFace 임베딩을 표적으로 삼는 것이 현실적.
  - **얼굴 정렬(affine alignment) 단계 생존**이 실전 성패를 가르는 요소(IDProtector).
  - CW 풀 레시피(마진+tanh+이진탐색)가 디퓨전 얼굴 보호 분야에 적용된 선례 없음 → **본 연구의 차별화 포인트**.
  - 모든 순수 섭동 방어는 정화(purification) 공격에 취약함이 문헌상 일관되게 보고됨 → 최종 평가에 반드시 포함.

전체 문헌 검토 보고서: `디퓨전_얼굴보호_연구검토_한국어.md` 참고.

---

## 1. 타겟 파이프라인 분석: InstantID

### 1.1 데이터 흐름 (업로드된 ComfyUI 워크플로우 + nosiu/InstantID-faceswap 코드 기준)

```
소스 얼굴 이미지 (face_image, "wong.jpg" 역할)
   │
   ▼
InsightFace (antelopev2) 검출+정렬+임베딩 추출
   │  → face_emb (ArcFace 512-d 임베딩)
   │  → kps (5점 얼굴 keypoint)
   ▼
Resampler (FaceEmbedCombine / IP-Adapter용 projection)
   │  → face_conditioning (IP-Adapter 디커플드 크로스 어텐션 토큰)
   ▼
   ├─► ControlNetInstantIdApply (IdentityNet)
   │      - control_net residual을 UNet 블록에 주입 (포즈/구조 가이던스)
   │      - face_conditioning을 IdentityNet 조건으로도 사용
   │
   └─► IP-Adapter 디커플드 크로스 어텐션
          - UNet 각 블록의 cross-attn에 K/V로 주입되어 "신원" 정보 전달

타겟(배경/포즈) 이미지 (pose_image, "winter.jpg" 역할)
   │
   ▼
VAEEncode → latent + SetLatentNoiseMask (얼굴 영역만 마스킹)
   │
   ▼
KSampler (steps=30, denoise=0.7, euler/karras)
   - positive/negative에 ControlNetInstantIdApply 출력 연결
   - 디노이징 동안 IP-Adapter cross-attn이 매 스텝 신원 주입
   ▼
VAEDecode → ImageScale → ImageCompositeMasked (마스크 영역만 합성)
   ▼
최종 출력 (소스 얼굴이 타겟 이미지에 합성된 결과)
```

### 1.2 공격(방어) 표적 후보와 우선순위

| 표적 | 위치 | 우선순위 | 근거 |
|---|---|---|---|
| ArcFace 임베딩 (face_emb) | InsightFace 출력, IP-Adapter/ControlNet 양쪽 입력의 공통 상류 | **1순위** | 단일 지점 공격으로 IdentityNet + IP-Adapter 양쪽에 동시에 영향. Diff-Protect/IDProtector가 입증한 "병목 = 인코더" 원칙과 일치 |
| IP-Adapter 디커플드 크로스 어텐션 K/V | UNet 각 블록 | **2순위** | CAAT/FaceShield/HAAD-KV가 입증한 비용 대비 효과 최고 표적. ArcFace만으로 부족할 때 추가 |
| affine 정렬 행렬 | InsightFace 내부 전처리 | **필수 보조 항** (단독 표적 아님) | 공격 자체가 아니라 "생존성" 확보용 — EOT로 처리 |
| ControlNet(IdentityNet) residual 직접 | UNet 블록 잔차 | **연구 보류** (탐색적 실험만) | 선행 연구 부재. 시간 여유 있을 때만 ablation으로 시도 |
| 전체 디노이징 루프(K-Sampler) | KSampler 30 step 전체 | **최후순위 / 선택적 보강** | VRAM/속도 비용 큼. 1·2순위로 ISM 하락폭 부족 시에만 1-step surrogate(Tweedie) 형태로 보강 |

---

## 2. 개발 환경 전략: ComfyUI vs 순수 diffusers

### 2.1 비교 요약

| 항목 | ComfyUI (`comfyui-instantId-faceswap`) | 순수 diffusers (`InstantID-faceswap`) |
|---|---|---|
| 그래디언트 접근성 | `torch.inference_mode()`로 감싸져 있어 **autograd 기본 비활성화** (업로드된 `instantID_faceswap.py` 확인됨) | autograd 그래프 그대로 노출, hook/checkpoint 적용 자연스러움 |
| 선행 논문과의 호환성 | 구조가 달라 비교 어려움 | IDProtector/FaceShield 등이 모두 diffusers 기반 — 손실 코드 이식 용이 |
| 전처리(마스크/KPS/회전) | 노드 재사용 가능 (`PreprocessImage`, `Draw KPS`, `Get Angle from face`) | 직접 포팅 필요 |
| Claude Code 자동화 적합성 | 서버/이벤트루프 구조라 부적합 | 일반 스크립트라 적합 |
| 디버깅 | 시각적 노드 그래프로 초기 이해에 유리 | 코드 레벨 디버깅 |

### 2.2 채택 전략: 하이브리드

1. **Phase 0(이해/베이스라인)**: 업로드된 ComfyUI 워크플로우(`instantID_faceswap.py/json`)를 그대로 1회 실행하여 무방어 상태의 합성 결과·ISM·FDFR 베이스라인을 확보. 또한 `PreprocessImage`, `Draw KPS`, 마스크 패딩 로직을 **참고용 사양서**로만 활용(코드 포팅 대상).
2. **Phase 1 이후(실제 공격 구현)**: `nosiu/InstantID-faceswap`의 `pipeline_stable_diffusion_xl_instantid.py` + `pipeline_stable_diffusion_xl_instantid_inpaint.py`를 기반으로 별도 저장소를 fork하여, `torch.inference_mode()` 대신 `torch.enable_grad()` 컨텍스트에서 동작하는 공격 전용 스크립트를 작성.
3. ComfyUI 결과와 diffusers 직접 구현 결과는 **동일한 체크포인트(Juggernaut-XL_v9 또는 YamerMIX_v8) + 동일 시드**로 1회 교차 검증하여 두 파이프라인이 동등한 출력을 내는지 확인 후 진행(파이프라인 이식 오류 방지).

---

## 3. 손실 함수 설계 (CW 프레임워크)

### 3.1 전체 구조

```
δ = tanh_reparam(w, epsilon)        # CW 변수 치환, 박스 제약 자동 충족
x' = x_src + δ

# 1순위 표적: ArcFace 임베딩
E_clean = ArcFace(x_src)            # 고정(고정된 타겟)
E_adv   = ArcFace(x')

D_id = 1 - cos_sim(E_adv, E_clean)  # 거리가 클수록 신원 인식 실패

# 2순위 표적(필요시): IP-Adapter 크로스 어텐션 응답
A_adv = IPAdapter_CrossAttn_response(x', K, V)
D_attn = variance(A_adv)            # 분산 ↓ = 어텐션이 신원 토큰에서 분산됨

# CW 마진 손실 (분류기 로짓 마진 → 임베딩 거리 마진으로 치환)
f(δ) = max(margin_target - D_id, -kappa)
     # margin_target: "이 정도 이상 ArcFace 유사도가 깨져야 보호 성공"으로 설정한 임계값

# 전체 목적함수
L(δ) = ||δ||_p (또는 LPIPS)  +  c * ( f(δ) + λ_attn * (-D_attn) )

# c는 이진탐색, 내부 루프는 Adam으로 w 업데이트 (tanh 덕분에 clip 불필요)
```

### 3.2 옵션: 1-step Tweedie 보강 항 (D_loop)

ArcFace+크로스어텐션 항만으로 ISM 하락폭이 부족할 경우에만 추가:

```
z_t = VAEEncode(x') + noise(t)               # 임의 타임스텝 t 샘플
eps_pred = UNet(z_t, t, conditioning(x'))
z0_hat = (z_t - sqrt(1-alpha_t) * eps_pred) / sqrt(alpha_t)   # Tweedie 1-step 예측

D_loop = MSE(z0_hat, VAEEncode(x_src))       # 타겟: 섭동 없는 소스로 수렴
```

전체 디노이징 루프 역전파(30 step 전체)는 **하지 않음** — VRAM/안정성 문제로 1순위 전략에서 제외(이전 논의에서 확정).

### 3.3 EOT(생존성 보강) 항

내부 최적화 루프 안에서 매 스텝마다 다음을 랜덤 샘플링하여 평균 손실을 계산:
- affine 정렬 행렬에 소폭 무작위 노이즈 주입 (IDProtector 방식)
- JPEG 압축 시뮬레이션(미분 가능 근사) 또는 리사이즈
- 약간의 크롭/패딩 변화

---

## 4. 실험 단계 (마일스톤)

### Phase 0 — 환경 구축 및 베이스라인 (1주)
- [ ] ComfyUI + `comfyui-instantId-faceswap` 설치, 업로드된 워크플로우 1회 실행 확인
- [ ] `nosiu/InstantID-faceswap` fork, diffusers 환경 구축, 동일 입력으로 동일 출력 나오는지 교차검증
- [ ] 평가용 얼굴 데이터셋 준비 (예: 자체 동의 얻은 얼굴 5~10명 × 소스/타겟 각각, 혹은 공개 데이터셋 일부)
- [ ] 무방어 베이스라인 측정: ISM(ArcFace cosine), FDFR(RetinaFace), PSNR/SSIM/LPIPS 측정 스크립트 작성

### Phase 1 — ArcFace 임베딩 공격 (CW, 1순위 표적) (1~2주)
- [ ] `torch.enable_grad()` 컨텍스트에서 InsightFace ArcFace 추출 경로를 미분 가능하게 wrapping
- [ ] tanh 재매개변수화 + 마진 손실 + c 이진탐색 구현
- [ ] 단독 실행 후 InstantID 파이프라인 전체에 태워 ISM 하락폭/PSNR/LPIPS 측정
- [ ] **판단 기준**: ISM 하락폭 ≥ 0.4 (IDProtector 보고치 기준) 미달 시 Phase 2 진행

### Phase 2 — 크로스 어텐션 K/V 교란 추가 (1주)
- [ ] IP-Adapter 디커플드 크로스 어텐션 모듈에 forward hook 설치, attention map 추출
- [ ] D_attn 항 추가, λ_attn 그리드서치
- [ ] Phase 1 단독 대비 ISM/FDFR 개선폭 비교

### Phase 3 — EOT 생존성 보강 (1주)
- [ ] affine 정렬 randomization, JPEG 미분가능 근사, resize augmentation 추가
- [ ] "RetinaFace 재검출 + 재정렬" 라운드트립 후에도 보호 효과 유지되는지 검증 (성공 기준)

### Phase 4 — PGD vs CW Ablation (필수, 1주)
- [ ] 동일한 손실 구성(D_id [+ D_attn])을 PGD(하드 L∞, ε 그리드: 4/8/16/255)로도 구현
- [ ] 동일 보호 효과(ISM 하락폭 매칭) 지점에서 PSNR/SSIM/LPIPS 비교
- [ ] 격자형 아티팩트 발생 여부 육안 평가 + 정량 비교(예: 고주파 성분 분석)
- [ ] 결과를 표/그래프로 정리 → 교수님 보고용 핵심 근거 자료

### Phase 5 — (선택, 시간 여유 시) ControlNet residual 직접 공격 탐색
- [ ] IdentityNet이 UNet 블록에 더하는 residual에 직접 손실 연결 시도(탐색적, 선행연구 없음을 감안)
- [ ] 효과 없으면 기록만 남기고 본 논문/보고서에는 "탐색했으나 한계" 섹션으로 보고

### Phase 6 — 정화(Purification) 내성 평가 (필수, 1주)
- [ ] DiffPure, JPEG 압축, bilateral/median 필터링 통과 후 보호 효과 잔존율 측정
- [ ] 실패 시 — 이것이 일반적 현상임을 문헌과 함께 명시(과장 금지)

---

## 5. 평가 지표

| 지표 | 도구 | 목적 |
|---|---|---|
| ISM (Identity Score Matching) | ArcFace cosine similarity | 보호 성공 여부의 핵심 지표 |
| FDFR | RetinaFace 검출 실패율 | 얼굴 자체가 검출되는지 |
| PSNR / SSIM | 표준 라이브러리 | 비가시성(픽셀/구조) |
| LPIPS | lpips 패키지 | 비가시성(지각) |
| 정화 후 ISM 잔존율 | DiffPure 등 적용 후 재측정 | 강건성(현실성 체크) |
| 연산 비용(시간/VRAM) | 각 phase 별 wall-clock, `torch.cuda.max_memory_allocated()` | PGD 대비 CW 비용 정량화 |

---

## 6. 디렉토리 구조 제안

```
protective-noise-instantid/
├── plan.md                          # 본 문서
├── reference/
│   ├── comfyui_workflow/            # 업로드된 json/py 그대로 보관(전처리 사양 참고용)
│   └── instantid_diffusers/         # nosiu/InstantID-faceswap fork
├── attack/
│   ├── cw_optimizer.py              # tanh reparam + margin loss + binary search
│   ├── pgd_baseline.py              # Phase 4 ablation용
│   ├── targets/
│   │   ├── arcface_target.py        # 1순위 표적
│   │   ├── crossattn_target.py      # 2순위 표적
│   │   └── tweedie_target.py        # 선택적 보강
│   └── eot.py
├── eval/
│   ├── metrics.py                   # ISM/FDFR/PSNR/SSIM/LPIPS
│   └── purification_test.py
├── data/
│   └── (소스/타겟 이미지 페어)
└── results/
    └── (phase별 결과 이미지 + 로그)
```

---

## 7. 주의사항 / 리스크

- **연구 윤리/동의**: 실험에 사용하는 모든 얼굴 이미지는 본인 동의를 받은 데이터 또는 라이선스가 명확한 공개 데이터셋(VGGFace2 등 연구 허용 범위)만 사용할 것. InsightFace 모델 자체도 비상업적 연구 목적 라이선스임에 유의(InstantID README 명시).
- **ControlNet residual 직접 공격(Phase 5)은 선행연구가 없는 탐색적 시도**이므로 일정에 여유가 없으면 과감히 생략하고 1~4 phase에 집중할 것.
- **정화 내성(Phase 6)에서 효과가 사라지는 것은 예상된 결과**이며 실패가 아님 — 이를 "한계점"으로 정직하게 보고하는 것이 학술적으로 더 방어 가능함.
- **PGD vs CW ablation(Phase 4)을 생략하지 말 것** — "CW가 더 낫다"는 주장의 유일한 정량적 근거.

---

## 8. 참고 문헌 (이전 보고서에서 발췌, 코드 작업 시 우선 참고)

- IDProtector, arXiv:2412.11638 — ArcFace 임베딩 공격 + affine 정렬 augmentation
- FaceShield, ICCV 2025, arXiv:2412.09921 — Attention Disruption Attack, Face Projector Attack
- Diff-Protect(SDS), arXiv:2311.12832, ICLR 2024 — 인코더가 병목, 디노이저는 견고
- CAAT, CVPR 2024, arXiv:2404.15081 — 크로스 어텐션 K/V 교란
- HAAD-KV, arXiv:2507.17554 — K/V만 정밀 교란
- PAP, NeurIPS 2024, arXiv:2408.10571 — tanh 재매개변수화 디퓨전 보호 적용 사례
- Carlini & Wagner, IEEE S&P 2017 — CW 공격 원 논문
- Anti-DreamBooth, ICCV 2023, arXiv:2303.15433 — ISM/FDFR 지표, PGD 예산별 PSNR/LPIPS 수치
- "Fragile by Design," AAAI 2026, arXiv:2511.10382 — 정화 공격 취약성

전체 검토 내용: `디퓨전_얼굴보호_연구검토_한국어.md`
