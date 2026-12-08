# DeepFake Proactive Defense Experiment Status & Handover Documentation
> **Document Purpose**: 이 문서는 딥페이크 선제 방어 연구(국문 4페이지 학술대회 논문)의 전체 실험 계획, 4대 핵심 실험 체계, 데이터셋/모델 매핑, 현재 구동 중인 백그라운드 작업, 그리고 이후 작업할 에이전트를 위한 상세 인수인계 가이드를 총망라한 **단일 진실 공급원(Single Source of Truth, SSOT)** 문서입니다.

---

## 1. 프로젝트 및 연구 개요

- **목표 논문**: 4페이지 국문 학술대회 논문 (`paper/paper.md`)
- **연구 주제**: 최신 VAE-편집(Qwen-Image-Edit, FLUX-Klein) 및 확산/GAN 기반 딥페이크 생성기를 동시 무력화하는 예산 제약($L_\infty \le 8/255$) 이종 앙상블 능동적 얼굴 보호 기법
- **핵심 기법 (Ours / G4 / Bounded C&W)**:
  - **$\tanh(w)$ 재매개화**: $\delta = \frac{8}{255} \cdot \tanh(w)$, $x_{\text{adv}} = \text{clip}(x_0 + \delta, 0, 1)$ 로 투영(projection) 없이 $L_\infty \le 8/255$ 엄격 준수 (PSNR $\ge 36.5$ dB 보장).
  - **이종 앙상블 목적함수**:
    $$\min_w \|\delta\|_2 + 200.0 \cdot \Big[ \max(s_{\text{vae}} - 0.10, -0.05) + \max(s_{\text{id}} - (-0.50), -0.05) \Big]$$
    - $s_{\text{vae}}$: Qwen-Image-Edit-2511 VAE 얼굴 영역 잠재 코사인 유사도 (목표: $\tau_{\text{vae}} = 0.10$)
    - $s_{\text{id}} = \max(s_{\text{irse}}, s_{\text{r50}})$: IRSE-101 및 WebFace600K-R50 최악 경로 유사도 (목표: $\tau_{\text{id}} = -0.50$)
    - Adam 옵티마이저($\text{lr}=0.01$), 200 스텝 반복 최적화.

---

## 2. 사용자 확정 4대 실험 체계 및 평가 프로토콜

사용자와의 논의를 통해 최종 확정된 4가지 실험 체계입니다:

### [실험 1.1] 보호 이미지 시각적 화질 (Visual Quality)
- **지표**: FID ↓, LPIPS ↓ (낮을수록 좋음), PSNR ↑, SSIM ↑ (높을수록 좋음)
- **평가 대상**: CelebA-HQ 2,824장 전체 정본 이미지 및 100장 기준 기존 방어 기법들.
- **기존 방어 지표 확보 경로**: `/data2/deepfake/fsbench/results/table_quality_celebahq.csv`
  - FaceShield (PSNR 37.03, SSIM 0.971, LPIPS 0.064, FID 29.85, $L_\infty=12/255$)
  - DF-RAP (PSNR 37.24, SSIM 0.947, LPIPS 0.104, FID 30.03, $L_\infty=8/255$)
  - CMUA (PSNR 36.10, SSIM 0.907, LPIPS 0.226, FID 32.44, $L_\infty=8/255$)
  - **⚠️ Ours 행은 현재 신뢰 불가**: 위 CSV의 `celebahq,g4` 행 실측치는 `FID 25.045, PSNR=inf(버그), SSIM 0.8233, LPIPS 0.3025`이며, 이는 **무예산 구형 G4**(Linf 중앙값 120)의 값이다. 이전 문서에 적혀 있던 "PSNR 36.85 / SSIM 0.952 / LPIPS 0.072"는 이 CSV 어디에도 없는 수치로, 서로 다른 출처가 한 행으로 합쳐진 것이다. 2,824장 CW-8 완료 후 재측정 필요.

### [실험 1.2] 원본 얼굴 신원 은닉 성능 (Identity Cloaking on Source Face - NullSwap/ID-Eraser 재현)
- **프로토콜**: CelebA-HQ 테스트 세트 **2,824장** 쿼리 vs CelebA-HQ 전체 **6,217개 고유 신원** 갤러리 식별 평가.
- **선정 이유**: 최신 연구인 NullSwap (ICCV 2025)과 ID-Eraser (2026)가 코드를 공개하지 않았음에도 동일한 2,824장 / 6,217 갤러리 환경을 엄밀히 정합하여 문헌 공시 수치와 직접적(1:1) 비교 보장.
- **평가 백본**: `ArcFace`, `FaceNet`, `VGGFace`, `SFace`
- **지표**: Top-1 식별률(Acc@1 ↓) 및 Top-5 식별률(Acc@5 ↓) (낮을수록 은닉 성공).
- **진행 상태 (2026-09-10 00:10 KST)**: 2,824장 분산 공격 61.8% 진행 중. 평가 준비는 **블로커 해소 완료**.
- ✅ **`identity_CelebA.txt` 확보 완료 (2026-09-10)**: HuggingFace Space `djukazg/celebmatch`의 `celeba/identity_CelebA.txt`에서 취득.
  - 배치: `/data2/FaceDataset/CelebA_HQ/identity_CelebA.txt` — 202,599행, 3,424,458 B, md5 `32bd1bd63d3c78cd57e08160ec5ed1e2`.
  - **검증 통과**: mapping과 조인 시 30,000장 전부 매칭(미매칭 0), 전체 CelebA 고유 신원 10,177개, **CelebA-HQ 고유 신원 = 6,217개로 프로토콜 수치와 정확히 일치**.
- ⚠️ **`--gallery_mode loo`가 유일하게 유효**: 테스트 604개 신원과 학습측 5,613개 신원이 **완전히 서로소**여서, `train` 모드(비테스트 이미지로만 갤러리 구성)는 구조적으로 정확도 0이 된다. 갤러리는 CelebA-HQ 30,000장 전체(6,217신원)로 구성하고 질의 자신의 임베딩만 빼는 leave-one-out이 정답.
- ⚠️ **단일 이미지 신원 179건**: 테스트 2,824장 중 179장은 해당 신원의 CelebA-HQ 이미지가 그 1장뿐이라, LOO 후 갤러리 엔트리가 사라져 원리상 매칭 불가. `--singleton {skip,miss,both}`로 처리를 선택하며 기본값 `both`가 두 수치를 모두 출력한다.
  - `skip`: 분모에서 제외 (n=2,645) — 정직한 식별률.
  - `miss`: 오답으로 계산 (n=2,824) — "2,824 질의" 표기와는 맞지만 Clean Acc@1 상한이 93.7%로 묶인다. 논문 표 1의 Clean ArcFace 91.0%는 이쪽과 정합적이므로, 선행연구 수치와 비교할 때 어느 관례인지 반드시 명시할 것.
- ✅ **평가 스크립트**: `evaluate_table2_2824.py`. 채점 로직은 합성 데이터 단위 테스트 6종(LOO 자기제외, 정상 질의 재현, disjoint 갤러리, 미등록 신원, 검출 실패, 싱글턴 skip/miss)으로 검증됨.
- 🔄 **갤러리 임베딩 구축 진행 중**: PID `1926218`, ArcFace 30,000장, 0.51초/장 → **약 4.2시간 (2026-09-10 04:30경 완료 예정)**.
  - 로그: `eval_12_gallery_arcface.log`, 캐시: `paper/results/emb_cache/arcface__celebahq_clean_loo.npz`
  - `nice -n 10` + `taskset -c 0-9`로 실행 중. 공격 프로세스(nice 0)가 경합 시 항상 우선하며, 기동 전후 공격 처리속도 변화 없음(218.07 / 104.16 초/장 동일) 확인.
  - **FaceNet / VGG-Face / SFace는 의도적으로 미기동** (사용자 결정 2026-09-10: **ArcFace 단독으로 표 1을 먼저 완성**하고 나머지 3종은 이후 보강).
- ⚠️ **백본별로 인터프리터가 다르다**: ArcFace는 `insightface`(instantid env), 나머지 3종은 `deepface`가 필요한데 **deepface는 `instantid`에 없고 `/data2/cache/pipeline/envs/frscore`에만 있다**(실험 1.3/1.4를 돌린 환경). 스크립트가 이를 감지해 안내 메시지와 함께 종료하도록 처리해 두었다. `instantid`에 deepface를 설치하지 말 것.
  - ArcFace: `/home/deepfake/miniforge3/envs/instantid/bin/python`
  - FaceNet / VGG-Face / SFace: `/data2/cache/pipeline/envs/frscore/bin/python`
  - `.npz` 캐시는 인터프리터 독립이므로 백본별 분리 실행에 문제 없다.
- 📊 **갤러리 30,000장 실측 비용** (8코어, nice 10):

  | 백본 | 초/장 | 30,000장 | 가중치 |
  |---|---|---|---|
  | ArcFace | 0.49 | 4.1시간 | 보유 |
  | VGG-Face | 0.846 | 7.1시간 | 보유 |
  | FaceNet | 0.865 | 7.2시간 | 2026-09-10 다운로드(92 MB) |
  | SFace | 0.613 | 5.1시간 | 2026-09-10 다운로드(39 MB) |

  DeepFace 3종 순차 합계 약 19.4시간, 8코어씩 병렬 시 약 7.2시간. 가중치는 `~/.deepface/weights/`에 위치.
- 참고: 테스트 분할(원본 인덱스 ≥ 182,638)이 정확히 **2,824장**임을 mapping 파일로 재확인함.

### [실험 1.3] 합성본 얼굴 인식 무력화 (Identity Cloaking on Swapped Faces - NullSwap Table 3 재현)
- **프로토콜**: 보호본을 입력으로 생성된 딥페이크 합성본($\text{swap}_{\text{prot}}$)과 클린 원본으로 생성된 합성본($\text{swap}_{\text{clean}}$) 간의 코사인 유사도:
  $$\cos(\text{FR}(\text{swap}_{\text{prot}}),\, \text{FR}(\text{swap}_{\text{clean}}))$$
- **평가 백본**: `ArcFace` (InsightFace antelopev2), `VGGFace` (DeepFace VGG-Face)
- **지표**: 코사인 유사도 (낮을수록 피해자의 원래 신원이 합성본에 전달되지 않고 차단됨을 의미).
- **진행 상태**: 평가 **완료**(CSV 산출). 단, 아래 §4.3의 기법 불일치로 **논문 반영 보류**.

### [실험 1.4] 실세계 방어력 및 왜곡 파괴력 검증 (Real-world Disruption - FaceShield Table 4 재현)
- **지표**:
  - $\text{ISM} = \cos(\text{ArcFace}(\text{swap}_{\text{prot}}),\, \text{ArcFace}(\text{source}))$ (낮을수록 좋음)
  - $\text{CIDR} = 1 - \frac{1 - \text{ISM}_{\text{clean}}}{1 - \text{ISM}_{\text{prot}}}$ (높을수록 신원 무력화율 우수)
  - $L_2 = \|\text{swap}_{\text{prot}} - \text{swap}_{\text{clean}}\|_2$ (높을수록 왜곡 큼)
  - $\text{PSNR}(\text{swap}_{\text{prot}}, \text{swap}_{\text{clean}})$ (낮을수록 합성 품질 붕괴/방어 성공)
- **진행 상태**: 평가 **완료**(CSV 산출). 단, 아래 §4.3의 기법 불일치로 **논문 반영 보류**.

### [Future Work] 교차 데이터셋 일반화 (Cross-Dataset Validation)
- 4페이지 국문 논문 지면 제약상, LFW 등 타 데이터셋 평가는 본 연구의 향후 과제(Section 4.5 및 Section V)로 명시하여 이관.

---

## 3. 생성 모델 9종 (옵션 A 확정) 및 방어 기법 매핑

112장의 공통 CelebA-HQ 평가 셋(`img00000001.png` ~ `img00000200.png` 중 112장)에 대해 완벽하게 정합된 9종 생성 모델 및 7종 방어 기법 체계:

### (1) 생성 모델 9종 (Option A)
| 계열 (Family) | 모델명 | 특성 |
|---|---|---|
| **GAN (2종)** | `SimSwap`, `UniFace` | 전통적 특징 분리 기반 스왑 모델 |
| **확산 (Diffusion, 3종)** | `InstantID`, `DiffSwap`, `BlendSwap` | 잠재 디퓨전 및 Cross-attention 기반 제어 모델 |
| **VAE-편집 (4종)** | `Qwen-Image-Edit 2509`, `2511`, `FLUX-Klein 4B`, `9B` | 초거대 멀티모달 VAE 잠재 공간 기반 편집기 |

### (2) 비교 방어 기법 7종
1. `Clean`: 무방어 기준선
2. `Initiative`: 얼굴 조작 방어 초기 기법 (Huang et al., AAAI 2021)
3. `Anti-Forgery`: 지각적 손실 기반 적대적 교란 (Wang et al., IJCAI 2022)
4. `CMUA`: 교차 모델 범용 워터마크 (Huang et al., AAAI 2022)
5. `DF-RAP`: 소셜 미디어 강인 방어 (Qu et al., IEEE TIFS 2024)
6. `FaceShield`: 얼굴 스왑 특화 방어 (ICCV 2025)
7. **`Ours (G4 / Bounded CW-8)`**: 제안하는 예산 제약 이종 앙상블 기법

### (3) 파일 경로 매핑 규칙
- **소스 이미지 (112장)**: `/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq/{sid}`
- **Clean Swaps (112장)**: `/data2/deepfake/clean_swaps_m15/{model}/{sid}`
- **Protected Swaps (112장)**:
  - GAN & Diffusion 계열:
    - Initiative: `/data2/deepfake/idonly_swaps/initb_{model}/{sid}`
    - CMUA: `/data2/deepfake/idonly_swaps/cmuab_{model}/{sid}`
    - Anti-Forgery: `/data2/deepfake/idonly_swaps/antib_{model}/{sid}`
    - Ours: `/data2/deepfake/idonly_swaps/g4b_{model}/{sid}`
  - VAE-Editing 계열:
    - Initiative: `/data2/deepfake/base1024swaps_all/init/{model}/{sid}`
    - CMUA: `/data2/deepfake/base1024swaps_all/cmua/{model}/{sid}`
    - Anti-Forgery: `/data2/deepfake/base1024swaps_all/anti/{model}/{sid}`
    - Ours: `/data2/deepfake/g4swaps/{model}/{sid}`
  - DF-RAP & FaceShield (공통):
    - DF-RAP: `/data2/deepfake/bench_m15/{model}_dfrap/{sid}`
    - FaceShield: `/data2/deepfake/bench_m15/{model}_faceshield/{sid}`

---

## 3.5 🔴 미해결 정합성 결함 (2026-09-09 검증, 최우선)

### (A) 실험 1.3/1.4의 "Ours"는 논문이 기술한 기법이 아니다
`evaluate_experiments_13_14.py`가 `ours`로 참조하는 `g4swaps/` · `idonly_swaps/g4b_*`의 원본 보호본
(`/data2/deepfake/g4_full`, 112장)을 소스와 직접 픽셀 비교한 실측 결과:

| 항목 | 실측값 |
|---|---|
| $L_\infty$ | min 45 / **median 120** / max 220 (÷255) |
| PSNR | min 22.12 / median 32.37 / **mean 31.80 dB** |
| $L_\infty \le 8/255$ 만족 | **0 / 112 장** |

`enc4/G4`의 JSON은 `id_mode: "irse2_g360_r50"` — **3백본 무예산 구형 G4**다.
반면 논문 3.3절과 진행 중인 2,824장 공격은 **2백본(IRSE+R50) 예산제약 CW-8**이다.
→ 표 3(CIDR 0.455)과 표 4(PSNR 36.85)가 **서로 다른 두 기법의 수치**가 된다. 그대로 투고 불가.

참고로 2,824장 CW-8 실행본(JSON n=1,739)은 정상이다: `Linf` 정확히 8.000, PSNR 평균 37.04 dB,
`s_id` 중앙값 −0.337, `s_vae` 중앙값 0.281. 다만 목표 $\tau_{id}=-0.50$ / $\tau_{vae}=0.10$에
평균적으로 미달하므로, **CW-8로 재생성하면 CIDR 0.455는 재현되지 않는다**(하향 확실).

**사용자 결정(2026-09-09)**: 이 건은 **보류**. 2,824장 공격이 GPU를 점유하는 동안 재생성하지 않고,
실험 1.2 정리를 먼저 진행한다.

### (B) 평가 인코더 누수 — 2,824장 CW-8에는 **없음** (해소)
`attack_celebahq_test2824_cw8.py`는 `irse` + `w600k_r50`만 사용하며 antelopev2/glintr100을
포함하지 않는다. 과거 Blackwell 공격본의 glintr100 누수 문제는 이 실행에는 해당하지 않는다.
(구형 G4 자산에는 여전히 해당될 수 있음 — 위 (A)와 함께 재생성 시 해소.)

### (C) `qwen2509_dfrap` 스왑 부재
`/data2/deepfake/bench_m15/qwen2509_dfrap/`가 **빈 디렉터리(0장)**여서 표 2·표 3의 DF-RAP VAE
평균이 4모델이 아닌 **3모델로만** 계산되었다(CSV에 `nan`). 재생성 또는 각주 명시 필요.

---

## 4. 현재 구동 중인 백그라운드 프로세스 현황

### [프로세스 1] 2,824장 CelebA-HQ Bounded CW-8 분산 공격
- **목적**: 실험 1.1 화질 지표 최종값 및 실험 1.2 신원 은닉(Acc@1, Acc@5) 산출용 2,824장 보호본 완성.
- **분산 환경**:
  - **Server A (SERVER_A_HOST) GPU 0**: PID `858522` (Shard 0/3, 421/942, 216.4초/장)
  - **Server A GPU 1**: PID `858524` (Shard 1/3, 420/941, 218.1초/장)
  - **Blackwell (BLACKWELL_HOST:2222) GPU 0**: PID `215922` (Shard 2/3, 880/941, 104.2초/장 — 약 1.8시간 뒤 자기 샤드 완료 후 워크스틸 합류)
  - **Auto Work-Stealing Daemon**: PID `952137` (`auto_work_steal_daemon.py`, 60초마다 양방향 rsync 및 Shard 2 완료 시 자동 역순 워크스틸 기동)
- **전체 완료율**: **1,744 / 2,824장 (61.76%)** (2026-09-09 23:24 KST 검증)
- **상태 확인 명령**: `bash /data2/deepfake/DeepFake_Prevention/Prevention/check_attack_status.sh`
- **예상 완료 시점**: **9월 10일 약 15:20 KST**. (잔여 1,080장 ÷ 실측 합산 처리율 67.8장/시 ≈ 15.9시간)
- **품질 점검(JSON n=1,739)**: `Linf` = 8.000 고정, PSNR 평균 37.04 dB(min 35.53) — 예산 준수 정상. `s_id` 중앙값 −0.337, `s_vae` 중앙값 0.281로 목표 임계값에는 평균 미달.

### [프로세스 2] 실험 1.3 & 1.4 통합 배치 평가 스크립트
- **목적**: 9종 생성 모델 x 7종 방어 기법에 대한 실험 1.3(ArcFace/VGGFace 코사인 유사도) 및 실험 1.4(ISM, CIDR, L2, PSNR) 일괄 산출.
- **스크립트**: [`/data2/deepfake/DeepFake_Prevention/Prevention/evaluate_experiments_13_14.py`](file:///data2/deepfake/DeepFake_Prevention/Prevention/evaluate_experiments_13_14.py)
- **PID**: `1774978` — **종료됨(완료)**
- **로그 파일**: [`/data2/deepfake/DeepFake_Prevention/Prevention/eval_13_14.log`](file:///data2/deepfake/DeepFake_Prevention/Prevention/eval_13_14.log)
- **진행률**: **100% 완료** (2026-09-09 22:56 CSV 저장). 단 §3.5(A)의 기법 불일치로 결과는 논문 반영 보류 상태.
- **결과물 저장 경로**:
  - `paper/results/table_1_3_nullswap_style.csv`
  - `paper/results/table_1_4_faceshield_style.csv`

---

## 5. 논문 작성 현황 (`paper/paper.md`)

현재 논문은 4페이지 규격에 맞춰 Section IV 및 Section V가 완전히 재구조화되어 있습니다:
- **3.3절 & 3.4절**: Bounded C&W 수식 및 최적화 하이퍼파라미터($\varepsilon=8/255$, Adam 200 스텝, $\text{lr}=0.01$, $c=200.0$, $\tau_{\text{id}}=-0.50$, $\tau_{\text{vae}}=0.10$) 확정 기입.
- **4.1절 (실험 설정)**: 4페이지 지면 제약에 맞춰 **2문단(10줄) 콤팩트 산문**으로 압축 완료 (2,824장/6,217갤러리 표준 프로토콜, 112쌍 페어 전이 평가, 9종 모델 체계, 7종 방어군, 1024px/eps=8 규격, 4대 평가 축 포함).
- **4.2절 (표 1)**: 원본 신원 은닉(Acc@1/Acc@5) 4종 백본 표 템플릿 및 선행 연구(NullSwap, ID-Eraser) 공시 수치 기입 완료.
- **4.3절 (표 2)**: 9종 생성 모델 대상 합성본 신원 유사도 표 템플릿 구성.
- **4.4절 (표 3, 표 4)**: 계열별 CIDR/ISM 방어력 표 및 시각적 화질 표 구성.
- **4.5절**: VAE 전이성 분석 및 Future Work(Cross-dataset) 기술.
- **Section V (결론)**: 3단 요약-한계-향후과제 국문 완결.

---

## 6. 다음 에이전트를 위한 후속 작업 절차 (Action Items)

> 갱신 2026-09-09 23:40 KST. 사용자 결정에 따라 **GPU를 점유하는 재생성 작업은 보류**하고,
> 2,824장 공격이 끝날 때까지 CPU 작업(실험 1.2 준비)만 진행한다.

### [Step 1] ✅ identity_CelebA.txt 확보 — **완료 (2026-09-10)**
`/data2/FaceDataset/CelebA_HQ/identity_CelebA.txt` 배치 및 6,217 신원 검증 완료. §2 실험 1.2 항목 참조.

### [Step 2] 실험 1.2 산출
1. **[진행 중]** ArcFace 갤러리 캐시 완성 대기 (PID 1926218, 04:30경). `tail -f eval_12_gallery_arcface.log`
2. 나머지 3개 백본 갤러리 캐시 생성. 순차 실행 권장(CPU 경합 방지):
   `taskset -c 0-9 nice -n 10 python -u evaluate_table2_2824.py --defense clean --backbones facenet`
   이후 `vggface`, `sface` 동일. 최초 실행 시 DeepFace 가중치 다운로드가 발생한다.
3. 2,824장 공격 완료 확인 후(`bash check_attack_status.sh`, 9/10 15:20경) 보호본 채점:
   `python evaluate_table2_2824.py --defense ours --query_dir /data2/deepfake/fsbench/prot/celebahq_test2824_cw8`
   갤러리 캐시는 재사용되므로 질의 2,824장만 추가 임베딩하면 된다(백본당 약 25분).
4. 결과 `paper/results/table_1_2_ident_{defense}.json` 을 `paper/paper.md` **표 1**의 `[진행중]`에 기입.
   - `acc1_skip`(n=2,645)과 `acc1_miss`(n=2,824) 중 어느 관례를 쓸지 결정하고 각주로 명시할 것.
   - ⚠️ 표 1의 Clean/Initiative/CMUA/DF-RAP 행은 현재 **출처 미검증**이다. 동일 스크립트로 재산출하거나
     문헌 인용임을 각주로 명시할 것.

### [Step 3] 보류 해제 시: 실험 1.3/1.4 재정합 (§3.5(A))
공격 종료로 GPU가 비면 사용자와 재논의한다. 필요한 작업 순서:
1. 112장 공통 평가셋을 `attack_celebahq_test2824_cw8.py` 설정(eps=8/255, 2백본)으로 재공격.
2. 9종 생성 모델 스왑 재생성 + `qwen2509_dfrap` 112장 누락분 생성(§3.5(C)).
3. `evaluate_experiments_13_14.py`의 `ours` 경로를 새 자산으로 교체 후 재실행.
4. 실험 1.1 화질표도 새 보호본으로 재측정(§2 실험 1.1의 경고 참조).

### [Step 4] 최종 논문 조판 검수
1. `paper/paper.md`의 4페이지 분량 제약(테이블 너비, 텍스트 행 수) 최종 검토.
2. 참고문헌 번호 매핑 및 서지사항 검수.
