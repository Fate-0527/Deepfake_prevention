# 딥페이크 방지 연구 계획서
## GAN 기반 Identity Vector 중립분포 정렬 노이즈 주입 기법

---

## 1. 프로젝트 개요

### 1.1 목적
SimSwap 등 GAN 기반 얼굴 교체 모델에서 소스 이미지의 identity vector가 타겟 이미지에 적용되는 과정을 방해하여, 합성 결과물이 타겟 이미지 원본과 동일하게 유지되도록 하는 적대적 노이즈 주입 기법을 개발한다.

### 1.2 공격 표면 (Attack Surface)
SimSwap의 파이프라인을 기준으로 취약점을 분석한다:

```
소스 이미지 → [ArcFace / ID Encoder] → identity vector z_id
                                              ↓
타겟 이미지 → [Attribute Encoder]  →  attribute features
                                              ↓
                                    [Generator G] → 합성 이미지
```

노이즈 주입 목표:
- z_id가 특정 인물의 identity 정보를 담지 못하도록 중립화
- attribute features와 z_id의 결합 과정에서 오염 유발
- 세 가지 표현 레벨(패치, 행렬, 벡터) 각각에서 독립적으로 접근

---

## 2. 핵심 이론 기반

### 2.1 중립 분포 (Neutral Distribution)

Identity vector가 어떤 특정 인물도 표현하지 않는 상태를 수학적으로 정의한다.

**정의:**
- `Z_neutral ∈ R^d` : identity encoder의 출력 공간에서 특정 인물 정보를 최소화하는 분포
- 실용적 근사: 다수의 무관한 얼굴로부터 얻은 identity vector들의 평균 분포 (또는 등방성 가우시안)

**중립 분포 추정 방법:**
1. **통계적 추정**: 대규모 얼굴 데이터셋(예: VGGFace2, CelebA)에서 무작위 샘플링 후 평균 및 공분산 행렬 계산
2. **최적화 기반**: 모든 클래스 centroid의 평균을 활용하는 클래스 중심 접근법
3. **등방성 가우시안 근사**: `Z_neutral ~ N(μ_avg, σ²I)`

---

## 3. 세 가지 접근 방법

---

### 방법 A: 벡터 기반 (Vector-Level Perturbation)

#### A-1. 개요
ArcFace 등 ID encoder의 최종 출력 `z_id ∈ R^d` (보통 d=512)를 직접 중립분포 방향으로 왜곡

#### A-2. 목적함수

**Cosine Similarity 기반:**
```
L_cos = 1 - cos_sim(z_id(x + δ), z_neutral)
      = 1 - [z_id(x+δ) · z_neutral] / (||z_id(x+δ)|| · ||z_neutral||)
```
최소화 목표: δ를 조절하여 `z_id(x+δ)`가 `z_neutral`에 가까워지도록

**Sinkhorn Distance 기반:**
```
L_sink = W_ε(p_z_id, p_neutral)
```
여기서 `W_ε`는 정규화된 최적 수송 거리 (Sinkhorn-Knopp 알고리즘으로 계산)

#### A-3. 최적화 과정
```python
# PGD (Projected Gradient Descent) 기반 노이즈 최적화
for step in range(N_steps):
    z_id_perturbed = encoder(x + delta)
    loss = cosine_distance(z_id_perturbed, z_neutral)
         + lambda * sinkhorn_distance(z_id_perturbed_batch, neutral_samples)
    delta = delta - lr * grad(loss, delta)
    delta = clip(delta, -eps, eps)  # L_inf constraint
```

#### A-4. 평가 지표
- Cosine similarity: `cos(z_id(x+δ), z_original)` ↓ (낮을수록 좋음)
- Identity retrieval rate (얼마나 누가 누군지 못 알아보는지)
- FID(Fréchet Inception Distance) 변화량 (시각적 품질 유지)

---

### 방법 B: 행렬 기반 (Matrix-Level Perturbation)

#### B-1. 개요
ID encoder의 중간 레이어 feature map `F ∈ R^{C×H×W}`를 행렬로 취급하여 Gram matrix 수준에서 중립화

#### B-2. 기반 이론
Gram matrix `G = F·F^T / (CHW)` 는 스타일/identity 정보를 인코딩한다.
중립 분포의 Gram matrix `G_neutral`과 유사해지도록 perturbation 설계

**목적함수:**
```
L_gram = ||G(x+δ) - G_neutral||_F²
       + λ · W_ε(vec(G(x+δ)), vec(G_neutral))
```

#### B-3. 중간 레이어 선택 전략
SimSwap 내 ArcFace의 레이어별 identity 기여도를 분석:
- 초기 레이어: 저수준 특징 (텍스처, 엣지)
- 중간 레이어: 얼굴 구조적 특징 ← **주요 타겟**
- 최종 레이어: 고수준 identity 표현

**레이어 선택 기준:** Grad-CAM 분석으로 identity 분류에 가장 기여하는 레이어 우선 타겟팅

#### B-4. Sinkhorn 적용
행렬 레벨에서의 분포 정렬:
```
W_ε(μ_src, μ_neutral) = min_{T≥0} Σ_{ij} C_{ij}T_{ij} - εH(T)
s.t. T1 = μ_src, T^T1 = μ_neutral
```
여기서 `C_{ij} = ||g_i - g_j||²` (feature gram matrix 간 비용 행렬)

---

### 방법 C: 패치 기반 (Patch-Level Perturbation)

#### C-1. 개요
소스 이미지의 국소 영역(패치)에 집중하여 최소한의 시각적 변화로 최대 identity 혼란을 유발

#### C-2. 패치 선택 전략

**Saliency-guided patch selection:**
```python
saliency = grad(z_id, input_image) ** 2  # 입력 픽셀별 identity 기여도
top_k_patches = argmax(patch_saliency_score(saliency))
```

**중요 패치 영역 (선험적 지식 기반):**
- 눈 주변 (periocular region): identity에서 가장 중요
- 코 형태
- 입꼬리 / 턱선
- 피부 텍스처 패치

#### C-3. 패치 perturbation 최적화
```
min_{δ_p} L_patch(z_id(x ⊕ δ_p), z_neutral)
         + λ_tv · TV(δ_p)         # 패치 내 매끄러움 제약
         + λ_vis · ||δ_p||_p      # 시각적 은폐 제약
s.t. ||δ_p||_inf ≤ ε_patch
```
여기서 `x ⊕ δ_p`는 선택된 패치에만 perturbation을 적용하는 연산

#### C-4. 패치 형태 옵션
| 옵션 | 형태 | 장점 | 단점 |
|------|------|------|------|
| 직사각형 패치 | 고정 위치 사각형 | 구현 단순 | 눈에 띌 수 있음 |
| 분산 패치 | 얼굴 keypoint 기반 여러 소형 패치 | 자연스러움 | 최적화 복잡도 증가 |
| 마스크 기반 | 얼굴 세그멘테이션 영역별 | 유연성 최대 | 사전 세그멘테이션 필요 |

---

## 4. 공통 최적화 프레임워크

### 4.1 통합 손실 함수

```
L_total = α · L_identity     (identity 중립화 손실)
        + β · L_distribution (분포 정렬 손실: Sinkhorn 또는 Cosine)
        + γ · L_visual        (시각적 품질 유지: LPIPS 또는 SSIM)
        + δ · L_reg           (정규화: L2 또는 TV norm)
```

하이퍼파라미터 탐색 범위:
- α, β, γ, δ ∈ [0.01, 10.0] (log scale grid search)
- ε (perturbation budget) ∈ {4/255, 8/255, 16/255}
- Step size (PGD): ε/10 ~ ε/4

### 4.2 알고리즘 선택

| 알고리즘 | 특성 | 권장 용도 |
|----------|------|-----------|
| PGD (Projected Gradient Descent) | 강력한 white-box | 기준선 확립 |
| C&W Attack 변형 | 최소 perturbation 탐색 | 시각적 품질 중시 |
| AutoAttack 변형 | 앙상블 기반 강인성 | 벤치마킹 |
| Stochastic PGD | 과적합 방지 | 전이 가능성 향상 |

### 4.3 Sinkhorn Distance 구현 계획

```python
def sinkhorn_loss(x, y, epsilon=0.01, n_iter=100):
    """
    x: (N, d) - perturbed identity vectors
    y: (M, d) - neutral distribution samples
    epsilon: regularization parameter
    """
    C = cost_matrix(x, y)  # (N, M) pairwise L2 cost
    # Log-domain Sinkhorn for numerical stability
    K = torch.exp(-C / epsilon)
    # Sinkhorn iterations
    u = torch.ones(N) / N
    for _ in range(n_iter):
        v = 1.0 / (K.T @ u + 1e-8)
        u = 1.0 / (K @ v + 1e-8)
    transport_plan = torch.diag(u) @ K @ torch.diag(v)
    return torch.sum(transport_plan * C)
```

---

## 5. 실험 설계

### 5.1 실험 환경

| 항목 | 사양 |
|------|------|
| 모델 | SimSwap (공식 구현체) |
| ID Encoder | ArcFace (IR-50) |
| 평가 데이터셋 | FaceForensics++, CelebA-HQ |
| GPU | NVIDIA A100 / RTX 4090 권장 |
| 프레임워크 | PyTorch 2.x |

### 5.2 실험 단계 로드맵

#### Phase 1: 중립 분포 추정 (1~2주)
- [ ] VGGFace2에서 10,000+ 샘플 ArcFace embedding 추출
- [ ] 분포 추정: 가우시안 fitting, GMM, kernel density estimation 비교
- [ ] 중립 벡터 `z_neutral` 확정 및 시각화 (t-SNE)
- [ ] 중립 분포의 identity neutrality 검증 (face verification score 확인)

#### Phase 2: 벡터 기반 (방법 A) 구현 및 검증 (2~3주)
- [ ] PGD 기반 최적화 루프 구현
- [ ] Cosine similarity 손실 함수 테스트
- [ ] Sinkhorn Distance 손실 함수 테스트
- [ ] L_inf, L2 제약 조건별 성능 비교
- [ ] 결과: identity 보호율 vs. 시각적 품질 trade-off 곡선 도출

#### Phase 3: 행렬 기반 (방법 B) 구현 및 검증 (2~3주)
- [ ] ArcFace 중간 레이어 feature 추출 hook 구현
- [ ] Gram matrix 계산 및 중립 Gram matrix 추정
- [ ] 레이어별 ablation study
- [ ] 방법 A와 성능 비교

#### Phase 4: 패치 기반 (방법 C) 구현 및 검증 (2~3주)
- [ ] Facial keypoint detection 기반 패치 선택 모듈 구현
- [ ] Saliency 기반 adaptive 패치 선택 구현
- [ ] 패치 크기 및 위치별 ablation study
- [ ] 방법 A, B와 성능 비교

#### Phase 5: 앙상블 및 전이 가능성 검증 (2주)
- [ ] A+B+C 조합 앙상블 실험
- [ ] 다른 모델로의 전이 가능성 테스트 (FaceSwap, FSGAN, HifiFace 등)
- [ ] Adaptive adversary (방어를 인지하는 공격자)에 대한 강인성 테스트

### 5.3 평가 지표

| 지표 | 설명 | 목표 |
|------|------|------|
| **Identity Protection Rate (IPR)** | 합성 후 원본 identity 인식 실패율 | ≥ 90% |
| **FID (Fréchet Inception Distance)** | 시각적 품질 저하 정도 | 원본 대비 ≤ 5% 변화 |
| **LPIPS** | Perceptual 유사도 | ≥ 0.95 (원본과 유사) |
| **SSIM** | 구조적 유사도 | ≥ 0.90 |
| **Face Verification Score** | 원본과 perturbation 이미지 동일인 인식률 | ≥ 95% (사람 눈엔 같아 보여야 함) |
| **Perturbation ε** | L∞ norm of noise | ≤ 8/255 |
| **Attack Success Rate** | SimSwap이 속은 비율 | ≥ 85% |

---

## 6. 주요 선행 연구 참고

| 연구 | 핵심 기법 | 관련성 |
|------|-----------|--------|
| FaceGuard (2022) | Adversarial perturbation on face images | 직접 참고 |
| Disrupting Deepfakes (Ruiz et al., 2020) | Identity-aware perturbation | 기법 참고 |
| Anti-Forensics via GAN (2021) | Distribution alignment | Sinkhorn 적용 참고 |
| SPoofing (2023) | Patch-based face protection | 패치 방법 참고 |
| Wasserstein GAN (Arjovsky et al., 2017) | Wasserstein distance 이론 | 거리 지표 이론 |
| Sinkhorn Distances (Cuturi, 2013) | 정규화된 OT distance | 핵심 거리 지표 |

---

## 7. 기술적 리스크 및 대응

| 리스크 | 설명 | 대응 방안 |
|--------|------|-----------|
| **White-box 가정** | 모델 파라미터 접근 불가 시 효과 감소 | 전이 가능성 실험으로 보완, universal perturbation 탐색 |
| **시각적 품질 저하** | 노이즈가 눈에 보일 경우 실용성 감소 | LPIPS 제약 강화, 주파수 도메인 노이즈 적용 |
| **Sinkhorn 수렴 불안정** | ε 값에 따라 수치적 불안정 | Log-domain 구현, warm restart 전략 |
| **중립 분포 의존성** | 잘못 추정된 중립 분포 → 효과 감소 | 다중 분포 추정 방법 앙상블 |
| **Adaptive Attacker** | 방어를 인지하는 모델로 우회 가능 | Stochastic perturbation, 입력 변환 기반 정화 내성 테스트 |

---

## 8. 파일 구조 (예정)

```
deepfake_prevention/
├── configs/
│   ├── vector_attack.yaml
│   ├── matrix_attack.yaml
│   └── patch_attack.yaml
├── src/
│   ├── neutral_distribution/
│   │   ├── estimator.py          # 중립 분포 추정
│   │   └── visualizer.py         # t-SNE 시각화
│   ├── attacks/
│   │   ├── base_attack.py        # 공통 PGD 루프
│   │   ├── vector_attack.py      # 방법 A
│   │   ├── matrix_attack.py      # 방법 B
│   │   └── patch_attack.py       # 방법 C
│   ├── losses/
│   │   ├── sinkhorn.py           # Sinkhorn Distance
│   │   ├── cosine.py             # Cosine Similarity 기반 손실
│   │   └── visual.py             # LPIPS, SSIM 손실
│   └── evaluation/
│       ├── identity_eval.py      # IPR, face verification
│       └── quality_eval.py       # FID, LPIPS, SSIM
├── experiments/
│   ├── phase1_neutral_dist/
│   ├── phase2_vector/
│   ├── phase3_matrix/
│   ├── phase4_patch/
│   └── phase5_ensemble/
├── notebooks/
│   └── analysis.ipynb
└── README.md
```

---

## 9. 명령 실행 우선순위 (다음 단계)

다음 명령 세션에서 이 계획서를 기반으로 아래 순서로 진행을 권장:

1. **`neutral_distribution/estimator.py` 구현** → 중립 분포 확정
2. **`losses/sinkhorn.py` 구현** → 핵심 거리 지표 구현
3. **`attacks/vector_attack.py` 구현** → 가장 단순한 baseline 확립
4. **평가 파이프라인 구축** → `evaluation/` 모듈
5. **`attacks/matrix_attack.py`, `attacks/patch_attack.py`** → 순차 구현
6. **앙상블 실험** → 성능 극대화

---

*최종 업데이트: 초안 v1.0*
*다음 검토: Phase 1 완료 후 갱신 예정*
