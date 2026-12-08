# N=100 IRSE 단독 검증 계획

- 작성: 2026-09-07
- 상태: **컨펌 대기**
- 목적: ID 손실항을 **IRSE-101 단독**으로 확정하고, 라인업 10종의 방어 성능을 N=100 에서 판정

---

## 1. 확정된 손실함수

```
min ‖δ‖₂²  +  c · [ h(s_vae − 0.10) + h(s_id + 0.50) ]

s_id  = IRSE-101 코사인 (ImageNet 정규화 → nearest 112)
ID_MODE = irse       가중치 파일 1개
τ_arc = −0.50        τ_vae = 0.10       λ_vae : λ_id = 1 : 1
STEPS = 200   BSEARCH = 3   EOT_K = 4   EOT_MIN = 0.25
```

**평가 인코더 미포함 확인**: `ID_MODE=irse` 는 병합 분기(`'glint' in ID_MODE` 또는 `max*`)에 걸리지 않아
`antelopev2 glintr100` 이 손실에 들어가지 않는다. N=17 실행의 JSON 교차검증(`s_irse` 만 기록)으로 확인 완료.

**선정 근거 (N=17 절제)**: 담당 6종 CIDR 기준 IRSE +0.464 / glint360k +0.327 / w600k +0.340.
두 채점기(glintr100, IR-SE-50)에서 모두 1위. 예산 보정 후에도 격차의 80% 가 인코더 고유 효과.

---

## 2. 라인업 (10종)

| 그룹 | 모델 | N=17 IRSE 단독 ISM | 95% CI |
|---|---|---|---|
| GAN | SimSwap | −0.208 | [−0.242, −0.174] 통과 |
| GAN | BlendFace | +0.217 | [+0.154, +0.286] 통과 |
| Diffusion | DiffFace | −0.024 | [−0.069, +0.019] 통과 |
| Diffusion | DiffSwap | +0.139 | [+0.084, +0.195] 통과 |
| Diffusion | IP-Adapter | +0.293 | [+0.236, +0.356] **경계선** |
| Diffusion | InstantID | +0.191 | [+0.097, +0.280] 통과 |

**VAE 4종(Qwen×2, Klein×2)은 이번 실행에서 제외한다.**
ID 인코더를 바꿔도 거의 안 움직이고(세 조건에서 +0.513~0.544), `s_vae` 항 담당이라
IRSE 확정 판단에 정보를 주지 않는다. Blackwell 스왑 4.5시간을 통째로 아낀다.
VAE 는 τ_vae 스윕(완료, 0.10 확정)과 본 실험에서 별도로 평가한다.

전이 평가군(라인업 외): inswapper, Ghost, Face-Adapter — IRSE 단독에서 12~13/17 실패. **한계로 명시**.

---

## 3. 미리 알고 들어가는 한계

**IP-Adapter 는 N=100 으로도 판정되지 않는다.** 평균 +0.293 과 임계 0.300 의 격차가 0.007 인데,
이를 가리려면 표준오차 0.0035 → **N ≈ 1,400** 이 필요하다. N=100 의 표준오차는 약 0.013.
→ 결과가 나오면 "임계 근처" 로 서술하고, 통과/실패로 단정하지 않는다.

**Qwen2511 은 확실히 임계 초과**이며 ID 인코더와 무관하다(VAE 항 담당). 한계로 명시한다.

---

## 4. 실행

### 4-1. 공격 (Blackwell, 4-way 샤딩)

소스: `/tmp/mainexp/attack_src/celebahq` 100장 (본 실험 Stage 3 와 동일)
마스크: `/tmp/mainexp/masks/celebahq`
출력: `/tmp/mainexp/protected_irse/celebahq`

```
NSHARD=4, SHARD=0..3  동시 실행
프로세스당 ~20GB × 4 = 80GB  (Blackwell 97GB)
```

장당 341초 × 100 ÷ 4 = **약 2.5시간** (순차 시 9.5시간)

**시드 고정 추가**: 이미지 이름 기반 `random.seed` / `torch.manual_seed` 를 넣어
샤딩 여부·재실행과 무관하게 같은 장은 같은 결과가 나오게 한다(논문 재현성).
지금까지 데이터와 미세하게 달라지므로 **이 실행부터 적용**.

기존 `protected_raw/celebahq` 5장(구 max3 조건)은 건드리지 않고 별도 디렉터리에 쓴다.

### 4-2. 스왑 (GAN·Diffusion 6모델 × 100장)

clean 기준선은 이미 확보돼 있다(DiffSwap 98 외 전부 100).

| 자원 | 모델 | 예상 |
|---|---|---|
| GPU0 | DiffFace 전반 50장 | 3.4h |
| GPU1 | DiffFace 후반 50장 | 3.4h |
| GPU0 (이어서) | InstantID | 1.5h |
| GPU0 (이어서) | DiffSwap · SimSwap · BlendFace · IP-Adapter | 0.8h |

DiffFace 를 두 GPU 로 반씩 나눠 3.4h → 이후 나머지 2.3h → **약 5.7시간**

⚠️ GPU1 에 외부 작업(`attack_ensemble_enc_local.py`, 20.7GB)이 상주 중.
여유 27GB 안에서만 쓰고, 시작 전 여유를 재확인한다. 부족하면 GPU0 단독으로 돌려 9h.

### 4-3. 집계

- 모델별 보호 후 ISM / CIDR / 개별 실패장 / 95% 부트스트랩 CI (GAN 2 + Diffusion 4)
- 이중 채점: glintr100(내부) + IR-SE-50(ICML2026 벤치마크 규약)
- 바닥값 `cos(소스ᵢ, 타겟ᵢ)` 페어별 계산 후 병기
- 예산: 성공률 · L2 · PSNR (성공분만)

**총 소요 약 8.5시간** (공격 2.5h + 스왑 5.7h + 집계 0.3h).
GPU1 을 못 쓰면 약 12시간.

---

## 5. 검증 장치 (사고 이력 반영)

| 시점 | 검사 |
|---|---|
| 시작 전 | `check_pins.sh` — 핵심 7파일 지문 대조 (08-31/09-04 무단 변경 이력) |
| 공격 시작 직후 | 로그에 `[irse] loaded` 만 있고 `[g360]`/`[r50]` 없음 확인 |
| 공격 완료 후 | JSON 에 `s_irse` 만 기록됐는지 교차검증 |
| 진행 중 | 프로세스 사망 시 자동 재시작, 40분 정체 시 메일 |
| 스왑 전 | Blackwell GPU 여유 확인 후 VAE 실행 (OOM 경합 방지) |

---

## 6. 산출물의 쓰임

이 실행의 보호본 100장은 **본 실험 Stage 3 의 CelebA-HQ `ours` 조건 그 자체**다.
검증이 끝나면 버리지 않고 Stage 4 로 이어진다. VGGFace2-HQ 100장은 이후 동일 절차로 수행.
