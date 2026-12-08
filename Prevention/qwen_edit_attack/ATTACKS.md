# 공격 전수 정리 — 어디를 / 어떻게 / 왜

작성 2026-07-16. 모든 수치는 실측 (스왑 출력의 ArcFace ISM, antelopev2/glintr100, 동일인 임계 ≈ 0.30).
무보호 baseline: **ISM_src = 0.5703** (피해자 Rihanna 얼굴이 그대로 나옴).

---

## 0. 위협 모델 / 파이프라인

```
  공격자 파이프라인 = Qwen-Image-Edit-2511 + BFS Head V5 LoRA (40-step)
  입력: image = [ image1 = target(Amanda, 장면/몸) , image2 = source(Rihanna, 이식할 머리) ]
  프롬프트: "Replace the entire person in image 1 with the woman in image 2 — her face, hair, black dress..."
  => 출력: Rihanna 얼굴이 Amanda의 Emmys 장면에 합성됨

  방어자(우리)가 통제 가능한 것: source(피해자 자신의 사진) 픽셀 뿐
  방어자가 통제 불가: 프롬프트, target, 모델, 스텝수
```

---

## 1. 어디를 공격할 수 있나 — 채널 지도

파이프라인에서 소스 이미지가 닿는 모듈:

| 채널 | 모듈 | 소스가 지나감? | 얼굴 신원을 나름? | 공격 가치 |
|---|---|---|---|---|
| **VAE 인코더** | AutoencoderKLQwenImage (127M) | O | **O (핵심)** | **유일한 유효 레버** |
| VLM | Qwen2.5-VL (~8B) | O (coupled) | X — 옷/스타일만 | 얼굴엔 무용 |
| Transformer | DiT 20.4B | (latent 경유) | 생성만 담당 | 미분 비용 과다 |
| ArcFace | glintr100 | **X (경로 밖)** | — | **공격해도 무효** |

**근거 (cross-model ablation, 6개 모델)**: VAE 채널의 소스를 타겟으로 치환 → **얼굴이 타겟이 됨**.
VLM 채널을 치환 → 얼굴은 소스 유지, **옷/스타일만 바뀜**. ⇒ **얼굴 신원 = VAE 채널**.
Qwen/Step1X/BAGEL(coupled), OmniGen2/FLUX/IP2P(decoupled) 전부에서 성립 = 아키텍처 독립.

---

## 2. 공격 계보 (시간순) — 무엇이 실패했고 왜

| # | 스크립트 | 공격 지점 | 손실함수 | 결과 |
|---|---|---|---|---|
| 1 | `cw_nulledit_attack.py` | Transformer (Tweedie 1-step) | `D = 1 − cos(z0_hat, z0_src)` → 출력=소스 유도 | **실패** — surrogate는 0.64→0.29인데 실제 출력 불변. 1-step이 40-step의 대리로 부족 |
| 2 | `cw_vae_direct.py` | **VAE (전체 latent)** | `D = 1 − cos(VAE(x′), VAE(x))` 최대화 | **성공(약)** — ISM 0.57→**0.39** (경계선) |
| 3 | `cw_vae_arcface.py` | VAE + ArcFace 앙상블 | `+ D_id(ArcFace)` | **무효** — ArcFace 임베딩은 파괴(cos −0.2)했지만 ISM 0.407 ≈ VAE단독. **ArcFace가 Qwen 경로 밖**이라 그럼 |
| 4 | `cw_vae_totarget` | VAE 전체 latent | `1 − cos(z_adv, z_tgt)` (타겟 유도) | **실패** — 35% 이동, 출력은 소스 유지 |
| 5 | `attack_faceregion.py` | **VAE (얼굴영역 latent)** | `1 − cos(faceLat(z_adv), faceLat(z_tgt))`, δ를 얼굴픽셀에 한정 | **실패(목표 기준)** — 48% 이동했으나 출력=**제3자** (ISM_tgt ≈ 0) |
| 6 | `sweep_attack.py` | 동상, ε 스윕 16/32/64/128 | 동상 | **결정적 negative** — ε=128(Linf 115)에서도 ISM_tgt ≈ 0. "출력=타겟"은 **어떤 예산에서도 불가** |
| 7 | `demo_repaint.py` | VAE 전체 latent → z_tgt | `‖VAE(x+δ) − z_tgt‖²`, 예산 16/64/255 | **원리 증명** — 예산↑ → protected 이미지가 **타겟 그림으로 변함**. "타겟 latent 도달 = 소스를 타겟으로 repaint" = 보호가 아님 |
| 8 | `attack_protect.py` | **VAE (얼굴영역 latent)** | **PGD-L∞**: `L = C·cos(faceLat(z′),faceLat(z_src)) + ‖δ‖₂`, `δ=ε·tanh(w)·M` | **성공** — ISM **0.262** @ε16. 단 **재압축에 취약** (jpeg50 → 0.503) |
| 9 | `attack_protect_eot.py` | 동상 + EOT(resize/blur/noise) | `L = C·E_t[cos(...)] + ‖δ‖₂` | 부분 개선 — jpeg 여전히 0.34~0.39 |
| 10 | `attack_protect_eotj.py` | 동상 + **EOT(DiffJPEG 포함)** | 동상 | **강건 성공** — ε32: clean 0.200 / jpeg50 0.243 / rs 0.282 |
| 11 | `attack_protect_eotj.py WHOLE=1` | VAE **전체** latent | `cos(z′, z_src)` (전체) | **반증 실험** — ISM 0.32 (얼굴영역 0.20보다 **나쁨**). 예산 희석 ⇒ **얼굴영역 집중이 옳음** |
| 12 | `attack_cw_true.py` | **VAE (얼굴영역 latent)** | **진짜 CW-L2** (아래 §3.2) | **최우수** — 같은 가시성에서 PGD보다 강함 |
| 13 | `attack_cw_eot.py` | 동상 + EOT(DiffJPEG) | CW-L2 + 변환별 margin 평균 | 진행중 — L2=40.9로 robust δ 확보 |

---

## 3. 손실함수 설계 — 두 계열의 차이

공통 기호:
```
  E(·)   = Qwen VAE 인코더 (고정, fp32, requires_grad=False)
  φ(x)   = faceLat(E(x))          얼굴영역 latent (918 / 16576 위치, 5-랜드마크 bbox → /8)
  φ_src  = φ(x_src)               상수
  s(x′)  = cos(φ(x′), φ_src) ∈ [−1,1]      "출력 얼굴이 얼마나 소스인가"의 대리지표
```

### 3.1 계열 A — PGD-L∞ (`attack_protect*.py`)

```
  δ     = ε · tanh(w) ⊙ M          ← tanh를 δ의 ε-예산 강제에 사용
  x′    = clip(x + δ, 0, 1)
  L(w)  = C · E_{t∼T}[ s(t(x′)) ]  +  ‖δ‖₂
          └ 포화 없음 (cos은 1→−1 끝없이 개선) ┘

  최적화: Adam(w), w₀ ~ N(0, 0.8²)   ← cos=1 은 최대점=평탄면(∇=0)이라 큰 초기화 필수
  손잡이: ε
```

**성격**: `s`에 margin/임계가 없어 **절대 포화하지 않음** → `C=200`이 크므로 **예산을 끝까지 소진**.
⇒ 이건 CW가 아니라 **ε-제약 L∞ 공격 = PGD**. (tanh 좌표계 + Adam으로 푸는 변형)
**부작용**: L∞ 박스 + tanh 포화 → **거의 모든 픽셀이 상한에 쌓임** → 조밀·균일 격자 → **잘 보임**.

### 3.2 계열 B — 진짜 CW-L2 (`attack_cw_true.py`, `attack_cw_eot.py`)

```
  x′    = ½·(tanh(w) + 1) ∈ (0,1)   ← tanh를 [0,1] 이미지 박스에 사용 (CW 본래 용도)
  δ     = x′ − x                    ← 예산 제약 없음. 크기는 손실이 결정
  f(x′) = max( s(x′) − τ , −κ )     ← MARGIN. 핵심!
             s > τ    → f = s−τ > 0  → ∇f ≠ 0 → s를 밀어냄
             s ≤ τ−κ  → f = −κ 상수  → ∇f = 0 → ‖δ‖₂²만 남음 → δ 축소 ★
  L(w)  = ‖δ‖₂²  +  c · f(x′)

  c 이분탐색: 성공 → hi=c, c=(lo+hi)/2 (더 작은 δ 시도) / 실패 → lo=c, c=(lo+hi)/2 또는 c×10
  평탄면 처리: x₀ = clip(x + U(−4/255, 4/255)) → w₀ = atanh(2x₀−1)
  손잡이: τ (목표 보호수준). ε 없음!
```

**EOT 버전** (`attack_cw_eot.py`): margin을 **변환별로 각각** 적용 후 평균 —
```
  L = ‖δ‖₂²  +  c · (1/(K+1))·Σᵢ max( s(tᵢ(x′)) − τ , −κ )     (‖δ‖₂² 는 1회만)
  성공 판정: EOT 평균 s̄ ≤ τ
```
이미 성공한 draw는 포화돼 gradient가 꺼지고 **어려운 draw(강한 JPEG)에 예산이 집중**됨.

**성격**: **희소(sparse) 노이즈** — 필요한 픽셀만 크게, 나머지는 정확히 0.

### 3.3 EOT 변환 분포 `T`
```
  jpeg (p=0.85, q~U{35..85})   ← 주 실패모드. 직접 구현한 미분가능 JPEG (diffjpeg.py)
  resize round-trip (p=0.5, s~U[0.5,1.0])
  gaussian blur (p=0.3, σ~U[0.6,1.1])
  quantization noise (항상, ±2/255)
```
전부 미분가능해야 `∇w`가 흐름. JPEG는 straight-through round로 구현 (PIL과 mean L1 ≈ 2/255 일치).

---

## 4. 실측 결과 총괄

### 4.1 보호 강도 vs 노이즈 크기 (clean 스왑)

| 방법 | 계열 | L2 | median\|δ\| (얼굴박스) | Linf | ISM_src |
|---|---|---|---|---|---|
| 무보호 | — | 0 | 0 | 0 | 0.5703 |
| `cw_vae_direct` (전체latent) | PGD | — | — | 12 | 0.392 |
| PGD ε16 (EOT 없음) | PGD | 21.7 | **12** | 16 | 0.2622 |
| PGD-EOTJ ε32 | PGD | 38.1 | 21 | 32 | 0.1997 |
| PGD-EOTJ ε64 | PGD | 59.7 | 29 | 64 | 0.1638 |
| CW τ=−0.1 | CW | 18.7 | 7 | 78 | 0.2742 |
| CW τ=−0.2 | CW | 22.5 | 8 | 118 | **0.3028** ⚠이상치 |
| **CW τ=−0.3** | CW | 30.9 | **12** | 142 | **0.1885** |
| **CW τ=−0.4** | CW | 49.2 | 19 | 149 | **0.1466** |

**핵심 비교 (동일 가시성 p50=12, 둘 다 EOT 없음)**: **CW 0.189 vs PGD 0.262** — 같은 노이즈로 CW가 훨씬 강함.

### 4.2 재압축 강건성

| 방법 | clean | JPEG q75 | JPEG q50 | resize×0.5 | 최악 |
|---|---|---|---|---|---|
| PGD ε16 (EOT 없음) | 0.262 | 0.391 | **0.503** | 0.424 | 0.503 |
| PGD-EOT ε16 (jpeg 미포함) | 0.383 | 0.374 | 0.427 | 0.375 | 0.427 |
| PGD-EOT ε24 | 0.233 | 0.344 | 0.386 | 0.273 | 0.386 |
| **PGD-EOTJ ε32** | **0.200** | **0.314** ✗ | 0.243 | 0.282 | 0.314 |
| CW τ=−0.3 (EOT 없음) | 0.189 | — | — | — | — |
| **CW+EOT τ=−0.3** | 0.201 | **0.292** | 0.256 | **0.198** | **0.292** ✓ |

EOT 없으면 JPEG q50이 보호를 거의 되돌림(0.26→0.50). **DiffJPEG를 EOT에 넣는 게 결정적**이었음.

### 4.3 최종 정면 비교 (둘 다 EOT, 노이즈 예산 거의 동일) — `head2head.py`

```
method               L2   p50   p90  Linf    RMS   |    clean   jpeg75   jpeg50   resize   worst   mean
--------------------------------------------------------------------------------------------------------
PGD-EOTJ ε32       38.1    21    30    32   5.45   |   0.1997   0.3140   0.2426   0.2824  0.3140 0.2597
CW+EOT τ=−0.3      40.9    16    40   140   5.84   |   0.2009   0.2922   0.2561   0.1982  0.2922 0.2369

임계 0.30 넘는 조건 수 —  PGD-EOTJ: 1/4   CW+EOT: 0/4
```

**CW+EOT 승** — 3가지 모두에서:
- **덜 보임**: median |δ| **16 vs 21** (전형적 노이즈 24%↓). p90/Linf는 CW가 높지만 그건 희소 꼬리라 안 보임.
- **최악값**: **0.292 vs 0.314** → CW는 **4조건 전부 임계 아래**, PGD는 JPEG75에서 뚫림(1/4 실패).
- **평균**: 0.237 vs 0.260.

⇒ **최종 권장 방법 = CW-L2 + EOT(DiffJPEG), τ=−0.3.**

---

## 5. 확정된 결론

1. **얼굴 신원 = VAE 채널** (6모델 독립 검증). VLM·ArcFace·Transformer는 얼굴 보호에 무용/과비용.
2. **"출력 = 타겟 얼굴"은 소스 노이즈만으로 불가능** — 어떤 ε에서도. 두 벽:
   - VAE는 준-단사 ⇒ 타겟 latent 도달 = **소스를 타겟으로 repaint** (보호 아님, `demo_repaint`)
   - bounded δ는 **비정상(adversarial) latent**만 만들고, 생성 prior가 그럴듯한 얼굴로 정규화 ⇒ 제3자
3. **얼굴영역 집중 > 전체 latent** (0.20 vs 0.32) — 예산 희석 때문.
4. **진짜 CW > PGD**: 같은 가시성(p50)에서 보호가 훨씬 강함. L∞ 박스는 **모든 픽셀을 상한에 쌓아** 오히려 잘 보이게 만드는 **부채**.
5. **Linf는 지각 지표로 부적합** — 320만 픽셀 중 최대 1개. **median \|δ\|** 를 봐야 함.
6. `~0.16 floor`는 **PGD의 비효율**이었음 (CW τ=−0.4가 0.147로 돌파).

## 6. 미해결 / 주의

- **τ=−0.2 이상치** (L2 22.5인데 ISM 0.303, τ=−0.1보다 나쁨) ⇒ surrogate(latent cos) → 출력(ISM) 매핑이 **단조가 아님**. 점 1개로 결론 금지, 다중 시드 필요.
- **CW+EOT 강건성 미측정** (스왑 진행중). 이게 나와야 PGD-EOTJ와 완전 공정 비교.
- 모든 결과가 **소스 1장 / 타겟 1장 / 시드 1개**. 일반화 주장하려면 다수 샘플 필요.
