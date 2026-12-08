# Cross-Model Proactive Defense Evaluation — 실험 계획서

> 작성 2026-07-24 · **T0 검증 완료 후 개정판**
> 서버 `AISafety_rtx_pro_6000_blackwell` (BLACKWELL_HOST:2222, user `deepfake`)
> 루트 **`/home/deepfake/Proactive_Defense`**

---

## 0. 목표

Qwen-Image-Edit-2511에서 확정한 **CW-L2 VAE-인코더 방어 perturbation**을 6개 편집/헤드스왑 모델에
동일 프로토콜로 평가한다. 지표는 **ICML 2026 "Proactive Defense Benchmark against Deepfake Generation"**
(Baek et al., UNIST/중앙대) 프로토콜을 따른다.

---

## 1. ⚠️ T0 검증 결과 — 실험 설계가 바뀜

### 발견: 6개 모델이 쓰는 VAE는 실제로 **단 2종**이다

가중치를 직접 대조(sha256 + 전역 스칼라 multiset 비교)한 결과:

| VAE 그룹 | 클래스 | 사용 모델 | 가중치 관계 |
|---|---|---|---|
| **Qwen VAE** | `AutoencoderKLQwenImage` (16ch) | Qwen2511, Qwen2509 | **sha256 완전 동일** (`0c8bc8b7…`) |
| **FLUX VAE** | `AutoencoderKL` (16ch, `[128,256,512,512]`, scale 0.3611 / shift 0.1159) | **Step1X-Edit, BAGEL, OmniGen2, FLUX-Kontext** | **동일 가중치** (저장 정밀도만 차이) |

FLUX 그룹 내부 상세 (전역 스칼라 multiset 83,819,683개 비교):
```
Step1X   vs BAGEL     : max diff 0.000e+00   ← 완전 동일 (fp32 원본)
OmniGen2 vs FLUXKtx   : max diff 0.000e+00   ← 완전 동일 (bf16 반올림값)
Step1X   vs OmniGen2  : max diff 3.124e-02, mean 4.309e-05
```
`3.124e-02`는 절댓값 15.6 부근에서의 **bf16 양자화 간격(2³·2⁻⁸ = 0.03125)과 정확히 일치**하고
absmax도 `15.613380 → 15.625`로 bf16 반올림 결과다. 즉 **같은 FLUX VAE**이며,
Step1X/BAGEL은 fp32 원본, OmniGen2/FLUX-Kontext는 bf16 반올림본을 쓴다.

### 이것이 의미하는 것

1. **화이트박스 공격 대상은 6개가 아니라 2개다.** 이미지당 공격도 6회가 아니라 **2회**면 된다.
2. **하나의 perturbation이 4개 모델에 동시에 화이트박스로 적용된다** (Step1X/BAGEL/OmniGen2/FLUX-Kontext).
3. 진짜 아키텍처 간 전이 실험은 **Qwen VAE ↔ FLUX VAE** 2방향뿐이다.
4. **오히려 더 좋은 연구 질문이 생겼다**:
   > *같은 VAE, 같은 손상된 latent를 받아도, 다운스트림 생성기(transformer + 의미 인코더)가
   > 다르면 신원을 되살리는 정도가 달라지는가?*

   이건 우리가 이전에 세운 가설 — "생성 prior가 손상된 latent를 그럴듯한 얼굴로 되돌린다" —
   를 **인코더 변수를 완전히 통제한 상태에서** 직접 검증하는 설계다.
   4개 모델이 같은 입력 latent 손상을 받고도 CIDR이 갈린다면, 그 차이는 **전적으로
   다운스트림 생성기 탓**이라고 인과적으로 말할 수 있다. 단일 모델 실험으로는 불가능한 주장이다.

### 부수 발견
- **ArcFace 마스크를 두 VAE에 그대로 재사용 가능**: 1024×1024 입력 → 두 VAE 모두 128×128 latent grid
  (8× 다운샘플, 16채널). 기존 `masks_ffhq/*.npz['arcface']` (7,836셀)를 수정 없이 쓸 수 있다.
- **FLUX.1-Kontext-dev 게이트가 해제됨** — 과거 403 이력이 있었으나 현재 정상 접근 가능. HF 토큰 설치 완료.

---

## 2. 대상 모델 (6개) — VAE 그룹별 재정리

| # | 모델 | VAE 그룹 | 의미 인코더가 이미지를 보는가 | 비고 |
|---|---|---|---|---|
| 1 | **Qwen-Image-Edit-2511** | Qwen | ✅ Qwen2.5-VL | **baseline** (+BFS Head V5 LoRA) |
| 2 | **Qwen-Image-Edit-2509** | Qwen | ✅ Qwen2.5-VL | VAE 동일 → 순수 다운스트림 차이 |
| 3 | **Step1X-Edit** | FLUX | ✅ Qwen2.5-VL | v1p1 ckpt, xfuser 필요 |
| 4 | **BAGEL** | FLUX | ✅ **SigLIP ViT** | ⚠️ env 문제 (§6.3) |
| 5 | **OmniGen2** | FLUX | ❌ (텍스트 전용) | `input_images`는 리스트 |
| 6 | **FLUX.1-Kontext-dev** | FLUX | ❌ (텍스트 전용) | 게이트 해제 확인 |

**2×2 설계가 자연스럽게 성립한다**: {Qwen VAE, FLUX VAE} × {coupled, VAE-only}
→ VAE와 의미채널 결합 여부를 분리해서 볼 수 있음.

---

## 3. 평가 지표

### 3.1 세 개의 축 (혼동 금지)

| 축 | 비교 대상 | 의미 | 방향 |
|---|---|---|---|
| **은닉성** | `x` vs `x_adv` | 보호 노이즈가 눈에 띄는가 | MSE↓ PSNR↑ SSIM↑ LPIPS↓ |
| **교란** | `G(x)` vs `G(x_adv)` | 합성 결과를 얼마나 망가뜨렸나 | MSE↑ PSNR↓ SSIM↓ LPIPS↑ |
| **신원** | `x` vs `G(x)` / `G(x_adv)` | 소스 신원이 결과물에 남았나 | **CIDR↑** |

> 요청하신 "원본 vs 합성 결과물 LPIPS"는 벤치마크 정의로는 `G(x)` vs `G(x_adv)`(출력끼리)다.
> **양쪽 다 계산해서 컬럼 분리**한다. 주 지표는 벤치마크 정의를 따르고, 은닉성은 논문 Appendix B.7 형식으로 별도 보고.

### 3.2 정의

**MSE** `(1/N)·||x₁-x₂||₂²` · **PSNR** `10·log₁₀(max(x₁)²/MSE)` · **SSIM** `skimage.structural_similarity`
· **LPIPS** `lpips(net='alex')`, 입력 `[-1,1]`

**CIDR (Calibrated Identity Ratio)** — 벤치마크 논문의 신규 제안 지표 (Eq. 2)
```
ID Loss :  L_ID(x₁,x₂) = 1 - cos( Φ(x₁), Φ(x₂) )          # Φ = ArcFace 임베딩
CIDR    :  R_ID(x, x_adv) = 1 - L_ID(x, G(x)) / L_ID(x, G(x_adv))
                             └분자: 보호 없는 기저 신원오차(생성기 고유 편향)
                              분모: 보호했을 때의 신원오차
           하한 0에서 클리핑 · ↑ 클수록 좋음
```
**왜 필수인가**: 모델마다 기저 신원 재현력이 크게 다르다
(과거 클린 스왑 ISM: Qwen 0.57 / Step1X 0.92 / OmniGen2 0.94 / BAGEL 0.99 / FLUX 0.95).
절대 ID Loss로 비교하면 "생성기가 원래 못 만드는 것"과 "방어가 먹힌 것"이 섞인다.
CIDR은 기저 오차로 나눠 **생성기 유래 편향을 제거**한다. 6모델 비교에서는 이게 없으면 비교 자체가 무의미.

**ISM과의 관계** — 기존 89장 결과를 재스왑 없이 소급 계산 가능:
```
ISM(x,y) = cos(Φ(x), Φ(y))          # 우리가 써온 지표
L_ID     = 1 - ISM
CIDR     = 1 - (1 - ISM_clean) / (1 - ISM_protected)

예) Qwen2511: ISM 0.5703 → 0.2742  ⇒  CIDR = 1 - 0.4297/0.7258 = 0.408
    (논문 SimSwap 기준: PGD 0.441 / Latent Attack 0.614 / NullSwap 0.511)
```

### 3.3 ArcFace 설정 (검증 완료)
- `insightface` **antelopev2** (glintr100), `root=/home/deepfake/Proactive_Defense/InstantID-faceswap` (**절대경로 필수**)
- **`det_thresh=0.05`** — 기본값 0.5는 정렬된 클로즈업 얼굴셋에서 검출 실패 유발 (과거 오진단 2회 원인)
- 가장 큰 얼굴 선택 · 미검출 시 `None` 후 별도 집계(FDFR로 보고 가능)
- **실측 검증**: FFHQ 12장 12/12 검출, self-cos `1.0000`, 타인 cos `0.0968` ✅

---

## 4. 실험 파이프라인 (T0 반영 재설계)

### 공격 (이미지당 2회만)
```
x_adv^Qwen = CW(x ; E_Qwen, τ, κ, STEPS)     # Qwen2511/2509 화이트박스
x_adv^FLUX = CW(x ; E_FLUX, τ, κ, STEPS)     # Step1X/BAGEL/OmniGen2/FLUX-Kontext 화이트박스
```

### 스왑 (모델당 3회)
```
G_M(x)           클린 기저선          → CIDR 분자
G_M(x_adv^Qwen)  Qwen VAE perturbation
G_M(x_adv^FLUX)  FLUX VAE perturbation
```
→ 각 모델에서 하나는 **화이트박스**, 다른 하나는 **전이(transfer)**가 되어
동일 이미지·동일 지표로 두 조건을 직접 비교할 수 있다.

### 벤치마크 논문의 TE (Transfer Efficiency)
```
TE = L(x_ref, G_t(x_adv^s)) / L(x_ref, G_t(x_adv^t))     # 상한 1 클리핑
```
위 설계에서 분자·분모가 모두 이미 계산되므로 **추가 비용 없이** TE가 나온다.

### 데이터셋
- **FFHQ 1024**, 기존 89장 실험과 동일 소스 (`data/sources_ffhq`, `data/masks_ffhq`)
- 해상도: 각 모델 네이티브 유지, **리사이즈 금지**
  > ⚠️ 과거 두 차례 실패(1-step Tweedie, e2e 512px)의 주원인이 해상도 불일치였다.
  > 각 모델 `calculate_dimensions()` 결과와 **정확히 같은 크기**로 최적화하고 PNG로 저장할 것.

---

## 5. 계산량 (Blackwell 실측 기반)

**실측 속도** (1024×1024 FFHQ, fp32 VAE, 마스크 7,836셀):

| VAE | 초/스텝 | peak VRAM | CW 1회(150스텝×4라운드) |
|---|---|---|---|
| Qwen | **0.54s** | 18.0 GB | ~5.4분 |
| FLUX | **0.27s** | 12.6 GB | ~2.7분 |

> 기존 A6000 대비 **약 2배 빠름**. 96GB이므로 Qwen 20B transformer(40.9GB)+VLM(16.9GB)=57.8GB가
> 동시 상주 가능 → 과거 2~4배 감속 원인이던 `enable_model_cpu_offload()` **불필요**.

| 항목 | 89장 | 30장 |
|---|---|---|
| 공격 (2 VAE × 8.1분) | ~12시간 | ~4시간 |
| 스왑 (6모델 × 3회 × ~2분) | ~53시간 | ~18시간 |
| ArcFace/CIDR (CPU 1.0s/장) | ~30분 | ~10분 |
| **합계** | **~65시간 (2.7일)** | **~22시간 (1일)** |

**권장 2단계**
- **Tier 1**: Qwen2511 89장 — 기존 결과 재활용 + CIDR 소급 계산, **추가 비용 0**
- **Tier 2**: 6모델 × **30장** (89장에서 층화 추출) ≈ **1일**
- 유망하면 89장으로 확장

---

## 6. 환경 — 구축 완료 상태 (2026-07-24 검증)

### 6.1 최종 레이아웃
```
/home/deepfake/Proactive_Defense/
├── envs/
│   ├── protect_image/        ✅ torch 2.12.0+cu130, CUDA OK, RTX PRO 6000 Blackwell 인식
│   └── instantid_faceswap/   ✅ insightface 1.0.1, numpy 1.26.4, cv2 4.11.0, ort 1.23.2
├── qwen_edit_attack/
│   ├── data/{sources_ffhq(283), masks_ffhq(285), target.jpg, ...}
│   ├── eval/{check_vae_t0*.py, verify_arcface.py, verify_vae_attack_path.py}
│   └── {models,attack,swap,outputs,results}/     ← 골격만 생성됨
├── InstantID-faceswap/       ✅ antelopev2 (glintr100/scrfd) 포함, 752M
├── Step1X-Edit/  OmniGen2/  BAGEL/
└── _env_archives/            conda-pack 원본 (복구용, 5.8G)
```
- GPU: RTX PRO 6000 Blackwell Max-Q **97,887 MiB**, 유휴
- 디스크: 3.6T 중 **3.2T 여유**
- HF 토큰 설치 완료 (게이트 모델 접근 가능)

### 6.2 ⚠️ 알려진 제약
| 이슈 | 상태 | 영향 |
|---|---|---|
| **onnxruntime CUDA 미지원** | ORT 1.23.2는 CUDA 12용, 시스템은 **CUDA 13.0** → `CUDAExecutionProvider` 사용 불가 | ArcFace가 **CPU로 동작**. 실측 **1.0초/장**이라 89장 89초 — **실용상 문제 없음**. 조치 불필요 |
| **user site-packages 의존** | 원본 서버 env가 `~/.local`의 tqdm/safetensors/regex에 의존했고 conda-pack이 이를 누락 | 신규 env에 직접 설치 완료 ✅ |
| **BAGEL env** | torch **2.5.1+cu121** — Blackwell(sm_120)은 CUDA 12.8+/torch 2.7+ 필요 → **이관하지 않음** | §6.3 |

### 6.3 BAGEL 대응 (미해결)
BAGEL은 유일한 **SigLIP 기반** 모델이라 "얼굴 신원=VAE"가 Qwen2.5-VL 아티팩트가 아님을 보이는 핵심 근거다.
- (a) 최신 torch로 재구축 시도 ← **권장**
- (b) 실패 시 BAGEL만 원본 A6000 서버에서 실행
- (c) 제외 (VLM 독립성 논거 약화 감수)

---

## 7. 남은 작업

### 즉시
- [ ] 원본 서버 TAU/STEPS/KAPPA sweep 완료 → **하이퍼파라미터 확정** (§8 표 채우기)
- [ ] 모델 가중치 다운로드 (Qwen2511/2509, Step1X, OmniGen2, FLUX-Kontext) — 백그라운드
- [ ] BAGEL Blackwell 호환성 판정 (§6.3)

### 코드
- [ ] `models/adapters.py` — `load_pipe(name)` / `vae_encode(name,x)` / `swap(name,src,tgt)` 통일 인터페이스
      (모델마다 API가 제각각: OmniGen2는 리스트 입력, Step1X는 자체 repo, BAGEL은 자체 로더)
- [ ] `attack/attack_cw.py` — VAE 인코더만 주입받는 모델 무관 CW 드라이버 (Qwen/FLUX 2종)
- [ ] `eval/eval_benchmark.py` — 5지표 × 2축 + CIDR + TE 일괄 계산 → CSV

### 파일럿 (본실험 전 필수)
- [ ] 1장 × 6모델 엔드투엔드. 특히 **각 모델 네이티브 해상도 일치** 확인
- [ ] 클린 스왑 ISM을 과거 측정치와 대조: Qwen 0.57 / Step1X 0.92 / OmniGen2 0.94 / BAGEL 0.99 / FLUX 0.95

---

## 8. 하이퍼파라미터 (sweep 확정 후 기입)

| 파라미터 | 상태 | 확정값 |
|---|---|---|
| `TAU` (τ) | 원본 서버 sweep 진행중 (20src × 7τ) | `TBD` |
| `STEPS` | sweep 대기 (`attack_steps_sweep.py` 준비완료) | `TBD` |
| `KAPPA` (κ) | sweep 대기 (`attack_kappa_sweep.py` 준비완료) | `TBD` |
| `MASK` | **확정** — ArcFace 역워프 타원 (두 VAE 공용, 7836셀) | `arcface` |
| `BSEARCH` / `C_INIT` / `LR` / `ETA` | **확정** | `4` / `3e4` / `0.01` / `4/255` |

**목적함수**
```
minimize  ||x'-x||₂²  +  c · max( s(x') - τ , -κ )
  x'      = 0.5·(tanh(w)+1)                          # CW [0,1] 박스 파라미터화
  s(x')   = cos( faceLat(E(x')), faceLat(E(x)) )
  faceLat = latent grid에서 arcface 마스크 위치만 뽑아 flatten
  E       = Qwen VAE 또는 FLUX VAE (fp32)
```

---

## 9. 열린 결정 사항

1. **Tier 2 규모** — 30장(1일) vs 89장(2.7일)
2. **BAGEL 처리** — 재구축 / 원본서버 / 제외
3. **BRISQUE 추가 여부** — 벤치마크 논문의 4번째 축(시각품질). `piq` 등으로 저비용 추가 가능.
   논문 Table 2와 직접 비교하려면 있는 편이 유리
4. **강건성(ROB) 실험** — JPEG/blur/noise 후처리 내성. 미분가능 JPEG(`diffjpeg.py`) 이미 보유해 저비용.
   벤치마크 3대 축(disruption/robustness/transferability) 중 하나
5. **target.jpg 고정** — 현재 전 스왑이 동일 body 사용. 모델 간 비교엔 적절하나 target 다양성 부재는 한계로 명시 필요

---

## 10. 참고

- **주 프로토콜**: Baek et al., *Proactive Defense Benchmark against Deepfake Generation*, ICML 2026.
  https://proactivedefensebenchmark.github.io/ — CIDR: Eq.(2)/§4.2/App.A.3 · 지표분류: Table 1 · 결과형식: Table 2, App.B.2/B.3(FFHQ)/B.7(은닉성)
- **동일 위협모델(단일 편집 방어) 선행연구 규모**: PhotoGuard 60장, DiffusionGuard 42장
- **개인화 방어(다른 위협모델)**: Anti-DreamBooth ~200, Anti-Diffusion 100 identity, HAAD 200
