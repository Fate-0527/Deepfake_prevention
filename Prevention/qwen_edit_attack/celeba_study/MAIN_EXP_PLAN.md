# 메인 실험 계획 (MAIN_EXP_PLAN) — 2026-09-07

정본 프로토콜(FaceShield 방식) 위에서 논문 본체 표를 완성하기 위한 실행 계획.
`EVAL_PLAN.md` 가 **무엇을 잴지**를 정의한다면, 이 문서는 **어떻게 돌리고 무엇이 나오는지**를 정의한다.

---

## 0. 현재 상태

### 확정된 것

| 항목 | 상태 |
|---|---|
| 소스/타겟 100 페어 × 2 데이터셋 | ☑ `fsbench/src/{ds}`, `meta/pairs_{ds}.csv` (1:1, 중복 없음) |
| 마스크 200/200 | ☑ `fsbench/mask/{ds}/*.npz` |
| 보호소스 **10방어 × 2ds × 100 = 2,000장, 전부 1024** | ☑ `fsbench/prot/{ds}/{method}` |
| 지표군 2.2 (화질) | ☑ `results/table_quality_{ds}.csv` |
| 채점 전용 격리 env `frscore` | ☑ ArcFace·FaceNet·VGGFace(deepface VGG16)·SFace·LPIPS·FID |
| 페어 러너 10모델 | ☑ (Face-Adapter `FA_PAIRS`, DiffSwap `DIFFSWAP_PAIRED`, DiffFace 신규) |

보호소스 10종: `clean · cmua · init · anti · dfrap · faceshield · g4 · disrupting · pgd · leat`

### 진행 중

| 작업 | 위치 | 비고 |
|---|---|---|
| **B**: bounded CW + IRSE 단독 (ε=8/255) 정본 200장 | Blackwell | Ours 최종 후보 |
| **A**: IRSE 단독 무제약 20장 | .33 GPU1 | 인코더 절제표 IRSE 열 재산출 |

### 미해결 (실험 착수 전 결론 필요)

1. ~~2.1 신뢰성~~ → **검증 완료: 현재 형태 사용 불가.** 검출·정렬 교란이 원인으로 확정(Jaccard 1.000). §5(a)
2. **Ours 최종 정의** — bounded(ε=8/255) vs 무제약 중 무엇을 헤드라인으로 할지
3. **VGGFace2-HQ 해상도** — 원본 512를 1024로 업스케일. CelebA-HQ(1024 네이티브)와 디테일이 다름

---

## 1. 스왑 생성 (Stage 3)

### 규모

```
100 페어 × 10 스왑모델 × 2 데이터셋 × 7 방어 = 14,000장
```

방어 7종 = `clean · cmua · init · anti · dfrap · faceshield · ours`
※ `clean` 필수 — CIDR·L2·PSNR 이 전부 "clean 합성 대비" 로 정의됨
※ 보너스 3종(`disrupting·pgd·leat`) 포함 시 20,000장

### 모델별 배치 (실측 기반)

| 모델군 | 모델 | 장당 | 장수 | 배치 |
|---|---|---|---|---|
| GAN | simswap, inswapper | ~2초* | 2,800 | A6000 |
| Diffusion | diffface, diffswap, faceadapter, ipadapter | 10~45초* | 5,600 | A6000 ×2 |
| VAE | klein4b, klein9b, qwen2509, qwen2511 | **193~227초(A6000)** / ~100초(Blackwell)* | 5,600 | 3장 전부 |

\* GAN·Diffusion·Blackwell VAE 는 **미실측 추정치**. Qwen A6000 만 실측(2026-09-07).

**Qwen A6000 구동법 (실측 확인)**

```python
pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()     # .to('cuda') 는 54GB 모델이라 48GB 에서 OOM
# 결과: peak 39.9GB, 장당 193~227초
```

기존에 "Qwen 은 Blackwell 전용" 이었던 것은 셋업 누락도 성능 선택도 아니라 `.to('cuda')` 때문.
오프로드로 A6000 2장을 추가 투입하면 Qwen 소요가 **78시간 → 약 40시간**.

### 예상 소요

| 범위 | 장수 | GPU 3장 기준 |
|---|---|---|
| CelebA-HQ 만, 7방어 | 7,000 | **약 1일** |
| 양 데이터셋, 7방어 | 14,000 | **약 2~2.5일** |
| 양 데이터셋, 10방어 | 20,000 | 약 3~3.5일 |

### 실행 순서 (중간에 멈춰도 표가 남도록)

```
1단계  CelebA-HQ × GAN 2종 × 7방어        1,400장   ~1시간
2단계  CelebA-HQ × Diffusion 4종 × 7방어  2,800장   ~8~18시간
3단계  CelebA-HQ × VAE 4종 × 7방어        2,800장   ~20시간
       → 여기서 CelebA-HQ 표 완성 (논문 1개 데이터셋 분량 확보)
4단계  VGGFace2-HQ 동일 반복              7,000장   ~1일
```

**착수 전 조건**: B 완료 → Ours 보호소스 200장 확정. 나머지 6방어는 이미 확정이므로
`clean·cmua·init·anti·dfrap·faceshield` 부분은 B 를 기다리지 않고 선행 가능.

### 출력 규약

```
fsbench/swap/{ds}/{method}/{model}/{pair_id}.png
```

---

## 2. 채점 (Stage 4)

전부 `frscore` env 단일 환경. 스왑이 끝난 셀부터 순차 채점 가능.

### 지표군 1 — FaceShield 대응

표 = **스왑모델(행) × 방어(열)**, 셀 = `L2 / ISM / PSNR`, 데이터셋별 분리

| 지표 | 정의 | 방향 |
|---|---|---|
| **ISM** | `mean cos( ArcFace(보호-swap_i), ArcFace(원본소스_i) )` | ↓ |
| **L2** | `mean ‖ clean-swap_i − 보호-swap_i ‖₂` (출력 픽셀) | ↑ |
| **PSNR** | `mean PSNR( clean-swap_i, 보호-swap_i )` | ↓ |

산출물: `results/table_faceshield_{ds}.csv`

### 지표군 2.3 — NullSwap/ID-Eraser 대응

표 = **스왑모델(행) × 방어(열)**, 셀 = `ArcF / VGGF`

```
mean cos( FR(보호-swap_i), FR(clean-swap_i) )     FR = ArcFace, VGGFace
```

산출물: `results/table_swapsim_{ds}.csv`

### 파생 지표 — CIDR

```
CIDR = 1 − (1 − ISM_clean) / (1 − ISM_prot),  0 으로 클립
```

기존 예비표와 연속성을 위해 병기. 표 = 모델(행) × 방어(열).

### 이미 완료

- **2.2 화질**: `results/table_quality_{ds}.csv` — FID/PSNR/SSIM/LPIPS, 10방어 × 2ds
- **2.1 신원매칭**: `results/table_idmatch_{ds}.csv` — 산출됐으나 **신뢰 보류** (§5)

---

## 3. 최종 산출물 목록

### 표

| # | 표 | 모양 | 근거 논문 | 상태 |
|---|---|---|---|---|
| T1 | 출력 교란 | 10모델 × 7방어, `L2/ISM/PSNR` | FaceShield 표4 | 스왑 대기 |
| T2 | 스왑 신원유사도 | 10모델 × 7방어, `ArcF/VGGF` | ID-Eraser | 스왑 대기 |
| T3 | CIDR | 10모델 × 7방어 | 자체 | 스왑 대기 |
| T4 | 보호소스 화질 | 7방어 × `FID/PSNR/SSIM/LPIPS` | NullSwap 표3 | **완료** |
| T5 | 소스 FR 회피 | 4FR × 7방어, `Acc1/Acc5` | NullSwap 표2 | **재설계 필요** (§5a) |
| T6 | 손실항 절제 | 인코더 조건 × 10모델 | 자체 | A 진행 중 |

각 표는 CelebA-HQ / VGGFace2-HQ 별도 + 평균 행(전체·GAN·Diffusion·VAE).

### 그림

| # | 그림 | 내용 |
|---|---|---|
| F1 | 라인업 그리드 | 원본소스 / 타겟 / 보호소스 + 10모델 스왑 결과 |
| F2 | 시각 vs 신원 | 출력은 비슷한데 신원은 안 뽑히는 대비 |
| F3 | t-SNE | ArcFace 512-d 임베딩, `metric='cosine'` |
| F4 | Pareto | x=화질(PSNR 또는 LPIPS), y=방어력(CIDR) — 방어별 산점 |

**F4 가 이번 설계에서 특히 중요.** ε 정합 문제(§4)를 정면으로 다루는 그림.

---

## 4. ε 예산 문제 — 설계의 핵심 쟁점

측정된 L∞ (보호소스 vs 클린, /255):

| 방어 | L∞ |
|---|---|
| CMUA · Initiative · DF-RAP · disrupting · PGD · LEAT | **6** (= ε 0.05) |
| Anti-Forgery | 9~17 |
| FaceShield | 12~32 |
| **Ours 무제약 CW** | **120~137** |

무제약 CW 는 ε 제약이 없어 baseline 대비 **20배** 섭동을 쓴다. 화질 표에서도 Ours 가
SSIM 0.79~0.82 / LPIPS 0.30 으로 전 방어 중 최하위였다. **예산 비정합 비교는 리뷰어의 첫 번째 표적.**

### 대응: bounded CW (ε=8/255)

현재 B 가 생성 중. 시험 1장 실측:

```
Linf 7.97 (경계 준수)   L2 33.5 (무제약 192~207 의 1/6)
s_irse -0.624 (τ_arc -0.50 초과 달성)
s_vae   0.178 (τ_vae 0.10 미달) ← 유일한 병목
mode = fallback(viol=0.0780)
```

**ε=8/255 에서 ID 항은 여유롭게 달성되고 VAE 잠재만 안 움직인다.** 대부분 `fallback` 으로
떨어질 것이므로, 보고는 성공률이 아니라 **도달한 s_irse / s_vae 분포**로 한다.
(원본 bounded CW 는 실패 시 "마지막 iterate" 를 저장했다. 최소위반 추적을 추가해 보완함.)

### 논문에서의 위치

- **주 표**: Ours = bounded ε=8/255 → baseline 과 같은 예산 대역
- **보조 행**: Ours-unbounded 를 "예산 상한을 풀었을 때" 로 병기
- **F4 Pareto**: 두 점을 곡선 위에 배치해 "다른 동작점" 으로 프레이밍

---

## 5. 착수 전 반드시 확인할 것

### (a) 2.1 신뢰성 — **검증 완료 2026-09-07: 현재 형태로 사용 불가**

`results/diag21_vggface2hq.json` · 진단 스크립트 `scratchpad/diag21.py`

**네 FR 의 실패 이미지 집합 일치도 (VGGFace2-HQ, n=100)**

| 방어 | 실패수 ArcFace/FaceNet/VGGFace/SFace | 교집합 | 합집합 | Jaccard |
|---|---|---|---|---|
| clean | 0/0/0/0 | 0 | 0 | — |
| **init** | 16/16/16/16 | 16 | 16 | **1.000** |
| **anti** | 6/6/6/6 | 6 | 6 | **1.000** |
| faceshield | 24/22/24/22 | 21 | 25 | 0.840 |
| cmua | 33/31/30/31 | 28 | 35 | 0.800 |

**Jaccard 1.000 = 네 FR 이 정확히 같은 이미지에서만 틀린다.**
ArcFace(512-d)·FaceNet(512-d)·VGGFace(4096-d)·SFace(128-d) 는 구조·학습데이터·차원이 모두 다르다.
이들이 일치한다는 것은 **실패를 결정하는 것이 신원 유사도가 아니라 상류(검출·정렬)** 라는 뜻이다.
섭동이 큰 faceshield·cmua 만 0.80~0.84 로, 상류 실패 위에 진짜 신원 교란이 일부 얹혔다.

**원인은 검출 임계값 사다리가 아니다.** init·anti 의 임계값 분포(27/42/31)가 clean(27/44/29)과 사실상 같다.
진짜 원인은 그 아래에 있다 —

> **clean VGGFace2-HQ 100장 중 det_thresh 0.10 에서 잡히는 것은 27장뿐.** 73% 가 임계값을 낮춰야 검출된다.

이 데이터셋 소스는 **512 원본을 1024 로 업스케일**한 것이라 실제 디테일이 없고 검출기 신뢰도가 낮다.
그 불안정한 검출 위에서 작은 섭동이 랜드마크를 흔들면 크롭이 바뀌고, 네 FR 이 한꺼번에 틀린다.
CelebA-HQ 가 전부 1.00 이었던 것은 같은 이야기의 뒷면 — 1024 네이티브라 검출이 안정적이라
어떤 방어도 효과가 없어 보인다.

**결론: T5 는 현재 형태로 논문에 쓸 수 없다.**
- CelebA-HQ: 천장 (10방어 중 9개가 Acc1 = 1.00)
- VGGFace2-HQ: 검출 불안정을 신원 교란으로 오독

**수정 방안 — 두 프로토콜 병기**

```python
kps = detect(clean_source_i)                          # 정렬은 clean 기준 1회
probe_crop = norm_crop(protected_i, landmark=kps)     # 동일 기하로 크롭
```

| 프로토콜 | 재는 것 | 비고 |
|---|---|---|
| 공유 정렬 (clean 기준) | **순수 신원 교란** | 검출 변동 제거 |
| 독립 검출 (현재) | 신원 + 검출 교란 합계 | 실제 위협 모델 |

둘의 차이가 곧 "검출 교란이 기여한 몫" 이며, 그 자체가 보고 가치가 있다.
**갤러리 확대는 이것을 고친 뒤에.** 지금 늘리면 잘못된 것을 더 정밀하게 잴 뿐이다.

### (b) 갤러리 크기

CelebA-HQ 는 10방어 중 9개가 `Acc1 = 1.00` (천장). 갤러리 100명으로는 변별 불가.

FR 추출 실측: **장당 2,607ms** (검출이 2,383ms = 91%). 30,000장이면 **21.7시간**.
※ `frscore` 의 onnxruntime 이 CPU 전용(CUDA provider 미인식)이라 검출이 느림.

선택지: CPU 다중 프로세스(1.5~3시간) / onnxruntime-gpu 재설치 / 갤러리 2,000~5,000 으로 축소.
**선결 과제: NullSwap·ID-Eraser 원 논문의 갤러리 크기 확인.** 근거 없이 3만을 고르지 말 것.

### (c) VGGFace2-HQ 업스케일

CelebA-HQ 는 1024 네이티브, VGGFace2-HQ 는 512 → 1024 업스케일.
2.1 에서 CelebA-HQ 전부 1.00 / VGG 0.67~0.94 로 갈리는 것이 이 차이 때문일 수 있다.
이전에 잡은 해상도 교란과 같은 종류이므로, **데이터셋 간 수치를 직접 비교하지 말고
각각 별도 표로 보고**한다.

---

## 6. 축소 사다리

시간이 부족할 때 잘라내는 순서. 위에서부터 버린다.

| 단계 | 조치 | 남는 장수 | 논문 영향 |
|---|---|---|---|
| 0 | 원안 (7방어 × 2ds) | 14,000 | — |
| 1 | 보너스 3종 미포함 (이미 반영) | 14,000 | 없음 |
| 2 | **CelebA-HQ 만** | 7,000 | 데이터셋 1개. FaceShield 도 데이터셋별 표를 낸다 |
| 3 | 페어 100 → 50 | 3,500 | 통계적 신뢰구간 넓어짐. 명시 필요 |
| 4 | 방어 4종 (clean·FaceShield·CMUA·Ours) | 2,000 | 비교군 축소. Initiative·Anti·DF-RAP 누락 |

**2단계까지가 안전선.** CelebA-HQ 단독으로도 T1~T4 가 완성되고, VGGFace2-HQ 는
추가 데이터로 나중에 붙일 수 있다.

---

## 7. 알려진 함정 (반복 방지)

이번 벤치마크에서 실제로 발생해 결과를 무효화했던 것들.

1. **같은 파일명, 머신마다 다른 내용** — `attack_ensemble.py` 가 로컬/Blackwell 에서 서로 달라
   정본 G4 가 두 구현으로 섞였다. → 머신 하나에서만 돌리거나, 파일명을 분리한다.
2. **환경변수가 파싱되지 않는데 로그에는 찍힘** — `ID_MODE`/`MERGE` 가 무시되고 백본은
   **체크포인트 파일 존재 여부**로만 결정됐다. json 에는 여전히 `id_mode` 가 기록된다.
   → 검증은 설정이 아니라 **출력 json 의 실제 항 구성**으로 한다.
3. **가중치 파일이 같아도 전처리가 다르면 다른 항** — IRSE-101 이 ImageNet norm(`attack_ensemble.py`)과
   `[-1,1]`(`attack_bounded_cw.py`)로 갈렸다. 절제표와 본실험의 전처리를 일치시킬 것.
4. **해상도 불일치** — baseline 을 256 네이티브로 두고 비교하면 방어력이 아니라
   해상도 페널티를 잰다. 전 방어를 동일 해상도(1024)에서 적용한다.
5. **파일 개수 = 성공 개수가 아님** — 공격 실패 시 clean 이미지를 그대로 저장하는 분기가 있었다
   (`mode:none`). → 개수가 아니라 **json 의 `success`/`mode`** 로 집계한다.
6. **검출 임계값이 지표를 오염** — §5(a).

착수 전 `swap_runners/check_pins.sh` 로 핵심 파일 지문 대조.

---

## 8. 요약 — 무엇을 하면 끝나는가

```
[선결]  2.1 검증 30분  →  갤러리 크기 결정  →  Ours 정의 확정(bounded 채택 여부)
   ↓
[생성]  스왑 7,000장 (CelebA-HQ)        약 1일    ← 여기서 논문 1편 분량 확보
   ↓
[채점]  T1(L2/ISM/PSNR) · T2(ArcF/VGGF) · T3(CIDR)     수 시간
   ↓
[확장]  VGGFace2-HQ 7,000장 + 채점       약 1일
   ↓
[정리]  F1~F4 그림 + LaTeX 표
```

**총 2~2.5일의 무인 연산 + 반나절의 검증·정리.**
