# exp256 메인 실험 — 설정·환경 전체 명세

작성 2026-10-31. 출처는 전부 실제 코드·설정 파일이며, 추정값에는 "추정"을 붙였다.
2026-10-31: τ = 0.65/0.65 로 메인 실험 구성(`runs/main_c065`)을 마쳤다. 실행은 사용자 확인 후.

---

## 0. 한눈에

| 항목 | 값 |
|---|---|
| 공격 | 원조(무제약) C&W — `attack_cw_unbounded.py` |
| 보호 대상 | 신원 공여 소스 이미지 (얼굴 교체의 id 슬롯) |
| 해상도 | 256×256 PNG (소스·타깃 모두) |
| 표본 | CelebA-HQ 200쌍 = 홀드아웃 150 + 튜닝 50 |
| 스왑 모델 | DiT 4종 (Qwen-Image-Edit 2509/2511, FLUX.2-klein 4B/9B) |
| 비교군 | Initiative, Anti-Forgery, DF-RAP, FaceShield(eps 8/12) |
| 지표 | ISM, CIDR |
| **τ_vae / τ_id** | **0.65 / 0.65** (2026-10-31 사용자 지정, 구성 완료·미실행) |

---

## 1. 손실함수

### 1.1 최적화 문제

```
min_x  ‖x − x₀‖²     s.t.   s_vae(x) ≤ τ_vae ,  s_id(x) ≤ τ_id
```

### 1.2 실제 구현

```
loss = cost + c · w_vae · h_vae + c · w_id · h_id

cost  = Σ (δ ⊙ wmap)²          δ = x_adv − x₀,  제곱 L2 (원조 C&W 규약)
h_vae = clamp(s_vae − τ_vae, min=0)
h_id  = clamp(s_id  − τ_id,  min=0)
```

`attack_cw_unbounded.py:466-473`

**재파라미터화** `x_adv = 0.5·(tanh(w) + 1)` → [0,1] 전 범위.
**상자 제약만 있고 L∞ 상한이 없다.** `--eps` 는 초기화 섭동 크기로만 쓰인다
(`_x = x₀ + U(−eps/255, +eps/255)`, 그 뒤 `w = atanh(2_x − 1)`).

**κ(confidence)는 2026-10-15 에 제거했다.** `clamp(·, min=−k)` 와 `max(·,0)` 은 기울기가
상수 오프셋만 다르고, 달성 판정은 τ 로 하면서 기울기는 τ−k 까지 밀어 둘이 어긋났다.

### 1.3 파라미터의 역할 — 중복 정리

- **τ_vae, τ_id — 유일한 실질 손잡이.** 힌지가 `max(s−τ,0)` 라 s가 τ 아래로 가면 기울기가 0이다.
  최적화는 정확히 τ 에서 멈춘다. c 를 키워도 작동점은 안 바뀐다.
  (실측: combo_grid 25칸 전부 viol=0, s_vae·s_id 가 각자 τ 에 소수점 셋째 자리까지 착지)
- **c — 가격(크기 축).** 이진탐색이 "제약을 만족시키는 가장 작은 c" 를 찾는다. 목표가 아니라 도달 수단.
- **w_vae, w_id — 비율 축이지만 실현가능 영역에서는 중복.** loss 에 `c·w_vae`, `c·w_id` 로 들어가
  이진탐색이 전체 배율을 흡수하므로 자유도는 비율 하나뿐이고, viol=0 에 들어가면 해가
  (τ_vae, τ_id) 로만 결정되어 비율조차 해에 영향이 없다. **값 0 은 그 항을 완전히 끄는 용도로만 쓴다.**
  τ=0 으로는 항이 꺼지지 않는다(코사인 0 = 임베딩 거리 71% 요구).

### 1.4 s_vae — VAE 항

```python
vae = AutoencoderKLQwenImage.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32)
z   = vae.encode((x*2−1).unsqueeze(2)).latent_dist.mode()
φ   = z[:, :, 0].permute(0,2,3,1)[:, m_face].flatten(1)
s_vae = cosine(φ_adv, φ_clean)
```

- 얼굴 영역 잠재 코사인. 마스크 `m_face` 는 ArcFace 5점 kps 로 만든 다각형을 **H/8 × W/8**
  격자에 래스터화한 것 — 256 입력에서는 **32×32**.
  ※ 코드 주석 `# Face mask for VAE latent (128x128)` 은 1024 시절의 잔재다. 동작은 `H//8` 로 올바르다.
- 마스크가 비면 전체 1로 대체.
- EOT 미적용 (`--eot_vae` 끔). VAE 인코딩이 K배로 느려지고, 기각된 축이다.

**이 항을 끄면 안 되는 이유:** DiT 계열은 ArcFace 벡터가 아니라 VAE + VLM 인코더 출력에서
얼굴을 복원한다. VAE 경로가 본체다.

### 1.5 s_id — 신원 항

```python
s_id = s_r50                      # --r50_only (현 설정)
     = max(s_irse_imn, s_irse_ss, s_r50[, s_g360])   # 기본(앙상블)
```

각 항은 EOT 뷰 K개의 평균. 현 설정은 **`--r50_only` 로 w600k_r50 단독**이다.
(근거: r50-only 절제에서 전체 CIDR 이 동일했고(.329/.330) DiT·Inswapper 는 r50 이 우세)

사용 가능한 백본:
| 기호 | 모델 | 전처리 |
|---|---|---|
| `s_irse_imn` | IRSE-101 | ImageNet 정규화 → nearest 112 (FaceShield/DiffFace 규약) |
| `s_irse_ss` | IRSE-101 (같은 가중치) | 전체이미지 [−1,1] → nearest 112 (SimSwap 규약) |
| `s_r50` | w600k_r50 (ONNX→torch) | ArcFace 5점 정렬 |
| `s_g360` | glint360k_r100 | 선택 (`--g360`) |

> **평가 인코더 누수 주의.** 채점의 ArcFace 는 antelopev2/glintr100 으로 r50 과 같은 계열이다.
> ID 주도 조건이 부풀려지므로 **IR-SE50 교차검증을 항상 함께 본다.** glint360k 를 공격에
> 넣으면 평가와 겹쳐 무효가 된다 — 넣지 말 것.

### 1.6 EOT

```python
views = [x] + [down(scale ~ U(0.25,1.0)) → up(원크기)] × (k−1)      # bilinear 왕복
```
`--eot_k 4 --eot_min 0.25`. 고주파에만 기대는 해를 배제해 전이성을 올린다. **ID 항에만** 적용.

### 1.7 tex_mask (현재 끔, `--tex_mask 0`)

```python
wmap = 1 / (local_std(9×9) + tex_mask) ,  평균 1 로 정규화
```
평탄한 영역의 섭동에 더 큰 벌점. **0 이면 `wmap=None`** 이라 cost 가 순수 제곱 L2 다.
τ=0.70 에서 돌린 검증은 바닥 효과(둘 다 안 보임)로 무효였고 재검증은 미완이다.

### 1.8 c 이진탐색

```
c_init=1000 에서 시작, bsearch=40 라운드
  성공 → c_hi=min(c_hi,c), c=(c_lo+c_hi)/2      (더 작은 δ 를 노린다)
  실패 → c_lo=max(c_lo,c), 상한 미정이면 c×10, 잡혔으면 이분법
best-iterate 는 라운드를 가로질러 유지. 위반이 작은 쪽 우선, 같으면 왜곡이 작은 쪽.
```
라운드마다 w 를 새로 초기화한다. 조기 종료: 최근 8라운드 최선 L2 개선 < 0.5% 면 중단.

---

## 2. 공격 실행 설정 (확정값)

| 인자 | 값 | 근거 |
|---|---|---|
| `--steps` | 800 | 400 > 200 이 전 축 지배 확인 후 상향 |
| `--lr` | 0.003 | 내부 최적 (스윕으로 확정) |
| `--bsearch` | 40 | — |
| `--c_init` | 1000 | — |
| `--eps` | 8.0 | **초기화 전용. L∞ 상한 아님** |
| `--eot_k` / `--eot_min` | 4 / 0.25 | — |
| `--r50_only` | 켬 | r50-only 절제 결과 |
| `--w_vae` / `--w_id` | 1.0 / 1.0 | 두 항 모두 켬 |
| `--tex_mask` | 0 | 미검증 |
| `--es_patience` / `--es_tol` | 8 / 0.005 | — |
| `--seed` | 7730 | 라운드 시드 = `seed + 1000·idx + rnd` |
| `--eot_vae` | 끔 | 기각 |
| **`--tau_vae` / `--tau_id`** | **미확정** | 아래 4절 |

옵티마이저 Adam. 스크립트 기본값(τ_vae 0.10 / τ_id −0.50)은 **무제약 스윕 시절의 유산이고
근거가 없다.** 반드시 명시적으로 넘길 것.

---

## 3. 환경

### 3.1 로컬 (보호본 생성)

```
GPU        NVIDIA RTX A6000 ×2, 49140 MiB, 드라이버 580.178.04
python     3.10.21   (/home/deepfake/miniforge3/envs/instantid)
torch      2.7.1+cu128  (CUDA 12.8)
diffusers  0.40.0
numpy      2.2.6
onnxruntime 1.23.2
insightface 1.0.1
```
실행 시 `PYTHONNOUSERSITE=1`, `CUDA_VISIBLE_DEVICES=<gpu>`.

### 3.2 원격 Blackwell (스왑)

```
호스트     deepfake@BLACKWELL_HOST:2222  (ryu-KNU01)
GPU        RTX PRO 6000 Blackwell Max-Q, 97887 MiB
python     ~/Proactive_Defense/envs/protect_image/bin/python
torch      2.12.0+cu130 / diffusers 0.39.0
직렬화     flock /tmp/exp256_bw_gpu0.lock  (GPU0 단일 점유)
```

### 3.3 환경 규칙 (위반 시 결과 무효)

- **버전 미고정 업그레이드 금지.**
- **실험 전 `swap_runners/check_pins.sh` 로 지문 대조.** 핵심 파일 6개 + 원격 1개의 md5.
  과거 2건의 무단 변경(08-31 `attack_ensemble.py`, 09-04 InstantID 파이프라인) 재발 방지용.
  불일치 시 메일 발송 + exit 2.
- **원본 방어/모델 저장소 코드는 수정하지 않는다.** 우리 래퍼 스크립트만 고친다.
- **다른 작업의 GPU 메모리를 침범하지 않는다.** `preflight` E2 가 검사한다.
- **실행 중인 스크립트를 제자리에서 수정하지 않는다.** bash 가 바이트 오프셋으로 읽어 깨진다.

---

## 4. 데이터

**평가셋 200쌍 (2026-10-31 확정)** — `val/ids_eval200.txt`, 정본 짝 `csv/clean_celeba_eval200.csv`
= 기존 200쌍 − τ 선정용 50쌍(`val/ids50.txt`) − 같은 인물 중복 2쌍(`val/eval_drop.tsv`) + 보충 52쌍(`val/ids_extra.txt`)
→ 홀드아웃 148쌍 + 보충 52쌍. 소스 256×256 PNG (`src256/celeba`, 이제 252장), 타깃 `tgt256/celeba` (252장).

**쌍 구성 규칙** (`build_eval_extra.py verify` 가 기존 200쌍을 소스·타깃 모두 200/200, 순서까지 재현)
- 소스는 0번부터 오름차순, 타깃은 29999번부터 내림차순으로 걷는다. k번째 소스 ↔ k번째 타깃
- CelebA-HQ 1024 를 antelopev2 **det_size 320**(기본 det_thresh 0.5)으로 검출, 얼굴 1개 이상
  (manifest det_score 가 이 설정에서 소수점 셋째 자리까지 재현. 640 은 화면을 채운 얼굴을 놓친다)
- 가장 큰 얼굴의 추정 나이 ≥ 18 (RUNBOOK). 실측 최소 21
- 신원 고유: 소스끼리, 그리고 타깃은 모든 소스 신원과도 겹치지 않음 (CelebA 신원 레이블)
- 원 구축 때 육안 검토로 뺀 5장: img00000057, img00000080, img00029964(눈 가림), img00029839, img00029823
  (`face_swap_dataset/meta/check/check_lowdet_celeba.png`)
- **보충분부터 추가:** 신원 레이블과 별개로 ArcFace 코사인 ≥ 0.35 이면 같은 인물로 보고 제외.
  CelebA 레이블 오류로 같은 사진에 다른 신원이 붙은 사례가 있다(img00000234/235, cos 1.000, 픽셀차 0).
- 보충분은 파일럿 40슬롯(9월 τ 재선정용) 인물도 제외. 256 저장은 PIL bilinear.

**같은 인물 검사 결과** (`check_dup_faces.py`, 540슬롯, cos ≥ 0.35 → 5쌍, `results/dup_faces_check.json`)
| 쌍 | cos | 소속 | 조치 |
|---|---|---|---|
| img00000234 ↔ 235 | 1.000 | 보충 후보 | 235 제외 (같은 사진) |
| img00000061 ↔ 206 | 0.978 | 평가 ↔ 평가 | 206 을 평가에서 제외 |
| img00000008 ↔ 022 | 0.750 | τ ↔ τ | 영향 없음 |
| img00000012 ↔ 171 | 0.363 | τ(confirm20) ↔ 평가 | 171 을 평가에서 제외 |
| 파일럿 5232 ↔ 4445 | 0.761 | 파일럿 내부 | 영향 없음 |

**τ 선정용 50쌍** — `val/ids50.txt`. combo_grid(3장)·confirm20(20장)이 여기서만 뽑는다.
preflight B2 는 `val/ids_eval200.txt` 를 평가셋으로 보고 튜닝 실험과의 겹침을 검사한다.

**짝짓기 함정:** 정본은 `csv/clean_celeba.csv`(기존 200) / `csv/clean_celeba_eval200.csv`(평가 200)의 역순 짝.
**정렬 zip 금지** (`run_main.sh`·`run_tau_cidr.sh` 의 스왑 단계에 남아 있다 — 다시 쓰지 말 것).
`run_cidr_cells.py` 는 config 의 `pairs_canon` 으로 정본 짝만 쓴다.

**JPEG 재인코딩 금지.** 공격 스크립트는 PNG 를 먼저 찾는다(`attack_cw_unbounded.py:339`).

---

## 5. 스왑 모델 (기본 추론 설정 — 변경 금지)

| 모델 | 저장소 | LoRA | 스텝 | 가이던스 | dtype | 시드 |
|---|---|---|---|---|---|---|
| klein4b | `black-forest-labs/FLUX.2-klein-4B` | `bfs_head_v1_flux-klein_4b` | 4 | 1.0 | bf16 | 0 |
| klein9b | `black-forest-labs/FLUX.2-klein-9B` | `bfs_head_v1_flux-klein_9b_step3750_rank64` | 4 | 1.0 | bf16 | 0 |
| qwen2509 | `Qwen/Qwen-Image-Edit-2509` | `bfs_head_v4_qwen_image_edit_2509` | 20 | true_cfg 4.0 | bf16 | 0 |
| qwen2511 | `Qwen/Qwen-Image-Edit-2511` | `bfs_head_v5_2511_original` | 20 | true_cfg 4.0 | bf16 | 0 |

LoRA 출처 `Alissonerdx/BFS-Best-Face-Swap`. qwen 계열은 긴 head_swap 프롬프트 사용(`run_main.sh` 의 `$UP`).

**주의:** 공격의 VAE 항은 Qwen-Image-Edit-2511 VAE 를 쓴다. 2509 와 2511 의 VAE 는 가중치가 같다
(sha256 0c8bc8b7…, 2026-10-31 확인). 즉 **qwen 2종은 VAE 화이트박스, klein 2종(FLUX.2 VAE, ca70d220…)은 전이** 설정이다.

---

## 6. 비교군 (보호본 생성)

| 조건 | 도구 | 예산 | 환경 |
|---|---|---|---|
| `ours8` / `ours12` | `attack_eot_pilot.py` (예산형) | L∞ 8 / 12 | Blackwell |
| `fs8` / `fs12` | FaceShield (`iccv25_faceshield`) | noise_clamp 8 / 12, 30 iter | 로컬 GPU1 |
| `init` | Initiative | eps 0.05 | 로컬 GPU1, simswap env |
| `anti` | Anti-Forgery | eps 0.05 | 로컬 GPU1 |
| `dfrap` | DF-RAP (원 코드 기본 타깃) | 원본 설정 | 로컬 GPU1 |

**비교군은 각 논문의 원 코드·원 메커니즘으로 돌린다.** 단순화한 대리 구현 금지
(DF-RAP 을 대리 구현했을 때 CIDR 0.005 가 나온 사례).

**해상도 교란 기록:** `init`/`anti`/`cmua` 의 1024 보호본을 bicubic 기준으로 빼 L∞ 27~29 가
나온 적이 있다. 256 통일로 해소됐지만, 해상도를 다시 섞으면 재발한다.

---

## 7. 지표

```
ISM  = cos( FR(원본 소스), FR(보호본의 스왑 결과) )        낮을수록 방어 성공
CIDR = max(0, 1 − (1 − ISM_clean) / (1 − ISM_prot))       높을수록 방어 성공
```

**CIDR 의 천장은 ISM_clean 과 같다.** (ISM_prot → 0 일 때 `1 − (1−ISM_clean)` = ISM_clean)
→ **clean ISM 이 다른 두 측정의 CIDR 은 직접 비교할 수 없다.**
3장 격자의 CIDR 0.14 가 낮아 보였던 것은 그 3장의 clean ISM 이 0.358 이었기 때문이고,
해상도 때문이 아니다(같은 256 에서 200장은 0.5454).

**평가 인코더 2종을 항상 함께 본다.**
| 인코더 | 구현 | 크롭 |
|---|---|---|
| ArcFace | insightface antelopev2 (glintr100) | 검출기 정렬 |
| IR-SE50 | REFace `model_ir_se50.pth` | 고정 `[35:223, 32:220]` → 112 (논문 CIDR 규약) |

둘이 어긋나면 그 조건의 우위는 평가 인코더 덕일 수 있다.

**보호 성공률 PSR (2026-10-31 추가)**
```
PSR = P[ cos(원본 소스, 보호본 스왑) < th ]       높을수록 방어 성공
```
CIDR 은 천장이 ISM_clean 인 상대 지표라 세트가 다르면 비교가 깨진다. PSR 은 분모가 없는 절대 지표다.
임계값은 `calc_fr_threshold.py` 로 CelebA-HQ 신원 675명·3,000장(src256 252장 제외, src256 과 같은
1024→bilinear→256 전처리, 채점기와 같은 인코더 전처리)에서 구했다 → `results/fr_threshold.json`

| 인코더 | EER | FAR 10% | FAR 1% | FAR 0.1% |
|---|---|---|---|---|
| ArcFace | 0.123 (4.27%) | 0.091 | 0.171 | 0.238 |
| IR-SE50 | 0.187 (3.74%) | 0.137 | 0.244 | 0.322 |

(2026-10-31 재계산: 갤러리 신원 675명·3,000장, src256 252장 전부 제외. 첫 계산(674명·2,999장, 200장 제외) 대비 차이 ≤ 0.008)

- **임계값이 높을수록 `cos < th` 가 쉬워져 방어에 유리하다.** 엄격한 FAR(0.1%) 단독 보고는 후한 쪽이다.
  EER·FAR 1%·FAR 0.1% 셋을 모두 싣는다.
- **보호 전(clean) PSR 을 항상 나란히 싣는다.** 높은 임계값에서는 보호 없이도 이미 기준 아래인 스왑이 있다
  (참고값 — 기존 200쌍·첫 임계값 기준 klein9b clean: EER 3.0% / FAR1% 5.0% / FAR0.1% 9.5%).
- 구 `score_all.py` 의 `TH = 0.28` 은 출처 기록이 없고 FAR 0.1% 임계값(0.238)보다 높다 —
  표의 어느 운용점보다 방어에 유리하다(klein9b clean 13.5% 가 이미 "보호 성공"). 쓰지 않는다.
- `score_cidr_cells.py` 가 세 운용점의 PSR 과 clean PSR 을 함께 출력한다.

**화질 지표:** L2, L∞, PSNR, `>8/255` 비율. 단 **최종 판정은 육안**이다 —
수치 지표는 ID 항이 만드는 윤곽 왜곡을 잡지 못하는 것이 확인됐다.
육안 판정 기준 이미지는 `img00024711` (평탄도로 고르면 흰 배경에 속는다).

---

## 8. 미확정 슬롯

### τ_vae / τ_id — 진행 중

`runs/confirm20` (2026-10-31 00:52 시작, 3칸 × 20장, 약 19시간 추정).

| 칸 | τ_vae / τ_id | L∞ 평균(3장) | 노선 |
|---|---|---|---|
| C_V070_I065 | 0.70 / 0.65 | 15.0 | 무제약 성능 |
| C_V075_I070 | 0.75 / 0.70 | 14.0 | 곡선 중간 |
| C_V085_I075 | 0.85 / 0.75 | 12.7 | fs12 예산 정합 |

**이 실험이 답하지 않는 것:** 어느 칸이 최종 설정인지. 육안 판정이 필요하고,
수치만으로는 더 깊은 τ 가 항상 이긴다(CIDR 이 τ 에 단조).

### 예산 노선

두 노선 모두 **원조 C&W 로 돌린다.** 예산 정합은 bounded 공격으로 갈아타는 게 아니라
τ 로 L∞ 착지점을 맞춰서 얻는다. 격자 25칸 전부 L∞ > 8 이므로 **eps=8 정합은 불가능**하고,
가장 느슨한 칸(0.85/0.85)도 L∞ 13 이 필요하다.

> **논문 최대 취약점:** 구 설정 Ours-G4 의 L∞ 중앙값이 120 으로 비교군(6) 대비 ~20배였다.
> CIDR 우위가 예산 정합 하에서 얻어진 것이 아니다. 이번에 예산-성능 곡선을 실어
> 단일 운영점을 변호하지 않는 방향으로 간다.

---

## 9. 실행 절차

```
체크리스트(preflight) → 파일럿 → 판정(pilot_report) → 승인 → 본 실험(supervise) → 메일
```

| 도구 | 역할 |
|---|---|
| `preflight.py <cfg> [pilot\|main]` | A1~F2 체크. 지문·GPU·홀드아웃 누수·근거 기재 검사 |
| `run_cells.py <cfg> <mode>` | 칸을 GPU 에 배분. 칸·이미지 단위 재개, 실패 2회 재시도, `DONE` 표식 |
| `pilot_report.py <cfg>` | 파일럿 판정 + 본 실험 시간 추정 |
| `supervise.sh` / `tools/watch_and_mail.sh` | 본 실험 감시 + 완료 메일 |
| `run_cidr_cells.py` / `score_cidr_cells.py` | 스왑(clean 먼저) / 2인코더 채점 |

후속 작업은 **`DONE` 표식 파일로만** 건다. 대기 조건을 쓰지 않는다.

`run_cells.py` 의 GPU 배분은 `cells[k::len(gpus)]` 라 **칸 수가 GPU 수의 배수가 아니면
불균등**하다. 3칸/2GPU = (2칸, 1칸) 이므로 벽시계 시간은 전체 GPU시간의 2/3 다.

---

## 10. 메인 실험 구성 — `runs/main_c065` (2026-10-31, 미실행)

| 파일 | 역할 |
|---|---|
| `runs/make_main_cfg.py` | 설정값의 유일한 출처 → `runs/main_c065/config.json` |
| `run_pool.py` | 보호본: (칸,이미지) 단위 공유 큐. 로컬 GPU 0·1 + 빈 Blackwell. 시드 `7730+1000k` 로 정합, 매 장 args 15개+시드 대조 후 반입 |
| `run_cidr_cells.py` | 스왑: 정본 역순 짝, clean + c065, 모델별 (qwen2509 추가) |
| `score_main.py` | 채점: A 화질 / C 방어(ArcFace·IR-SE50, CIDR, PSR 3점) / G 원격 재현성 / E 시간 |
| `runs/chain_main_c065.sh` | 위를 잇는 체인. 파일럿 → 본 → 스왑 → 채점, 단계마다 메일 |

- 표본: **평가셋 200쌍(홀드아웃 148 + 보충 52)**, 소스:타깃 1:1. τ 선정용 50쌍과 이미지·인물 모두 분리 (4절).
- 비교군: 홀드아웃 148쌍은 기존 자산 재사용, 보충 52쌍은 `runs/build_extra_baselines.sh` 가 같은 명령으로 생성·스왑 후 표준 트리에 합친다.
- CIDR 분모는 모든 조건이 같은 기존 clean 스왑. 이번 세션 clean 은 원격 재현성 검증(G)에만 쓴다.
- 섭동량은 L∞ 가 아니라 L2·PSNR·SSIM·LPIPS 로 비교한다(C&W 는 c 로 L2 최소 섭동을 찾는다).
- 시작 전제: confirm20 종료(로컬 GPU 비어야 E2 통과).
