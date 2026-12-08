# 256 τ 경계 파일럿(1장 × 8모델) → GAN·Diffusion 평가 — 실행 계획 (v3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

작성 2026-11-10 · v2 2026-11-11 12:45 · **v3 2026-11-11 15:30**
v3 변경 이유: 사용자 지시 "실험 설계는 파일럿이니까, 이미지 한 장에 대해서 여러 합성 모델로 테스트" (11-11).
v2 전문은 `results/PLAN_tau256_gan_diff_v2.md`에 보존.
상태 **0단계 완료 (11-12 05:19)** — 보고서 `results/tau_lo256.md`, 그리드 `runs/tau_lo256/grids/`, 메일 발송. 사용자 육안 판정·후보 τ 선택 대기 → T5. (실행 지시: "blackwell 이용해서 파일럿 실험 띄워줘" 11-11 17:3x)
T1 확인 30항목·preflight 통과, 원격 동등성 통과(L2 상대차 1.11%), 공격 34회 Blackwell 진행 → 스왑·채점·보고·메일은 체인으로 자동.
실행 기록과 진행 확인 방법은 아래 "실행 기록 (11-11)" 절.

**Goal:** 256에서 τ 0.65/0.65 아래(양수 τ_id)를 이미지 한 장으로 펼쳐, 가시성 경계와 계열별(DiT·GAN·Diff) 방어 변화를 8개 합성 모델에서 함께 본다. 고른 τ는 20장 확인 → 승인 → 200쌍 본실험으로 간다.

**Architecture:**
- 0단계 `runs/tau_lo256`: img00000025 한 장 × τ_vae 7단 × τ_id 5단 = 35칸.
  - 0.65/0.65 칸은 B_k4m25 자산을 재사용한다(같은 설정, 같은 실효 시드 17730). 새 공격은 34회다.
  - 칸마다 보호본 가시성을 재고, 8개 모델로 스왑해(clean 포함 36조건) 지표 3군과 사용자 육안 그리드를 만든다.
- 1단계(사용자가 후보 τ를 고른 뒤): 후보 τ와 0.65/0.65를 confirm20 20장 × 8모델로 확인한다. v2의 "1단계"와 "0단계 b"를 합친 것이다.
- 2단계(승인 후): 정본 200쌍.
- 공용 채점기·드라이버의 일반화(v2 Part A)는 1단계로 미룬다. 1장 × 36조건은 실험 폴더 안의 스크립트로 충분하다.

**Tech Stack:** `attack_cw_unbounded.py`(instantid env) · `run_pool.py`·`run_cidr_cells.py`·`preflight.py`(기존) · 스왑 러너 원본(수정 금지, 환경변수 `PAIRS_CSV`·`SRC_OVERRIDE_DIR`로 구동) · 채점 comfy env(pdbench IR-SE50, antelopev2) · frscore env(skimage, deepface VGG-Face)

**Spec:** 사용자 요청 11-10(설정 슬라이드, 지표 3군) · 11-11 오전("0.65 아래를 모른다", "음수 τ_id 7×7은 비교 대상이 아니다") · 11-11 오후("파일럿이니까 한 장 × 여러 합성 모델") · `results/HANDOFF_gan_diff_attack.md` · `CHECKLIST.md`

---

## v2 → v3 변경 요약

| 항목 | v2 | v3 | 이유 |
|---|---|---|---|
| 이미지 | combo_grid 3장(28·09·47) | **img00000025 1장** | 사용자 지시. 그 3장은 원본 합성 유효성에서 탈락한다(아래 표) |
| 격자 | 5×5(τ_vae ≥ 0.45, τ_id ≥ 0.25) | **7×5**(τ_vae ≥ 0.35, τ_id ≥ 0.05) | 장당 공격이라 칸을 늘릴 여유가 있다. tau_deep_256의 E 0.35/0.35 권장 지점까지 덮는다 |
| 평가 순서 | 0단계와 1단계(B_k4m25 20장) 병행 | 0단계 → τ 결정 → 1단계 | 20장 평가는 고른 τ에 대해 한 번만 돈다 |
| DiffSwap 구성 | 200쌍 치환 실행 | **1쌍 실행(배치 1)** | 아래 Review Focus 1 |

## 지표 (사용자 11-12 확정 — 그리드 칸 글자와 보고서가 이 순서를 따른다)

| 줄 | 지표 | 비교 대상 | 정의 | 좋은 방향 |
|---|---|---|---|---|
| 0 | PSNR · SSIM · LPIPS · L2 | 소스 vs 보호본 | score_all 표 A·`quality_confirm20.csv` 와 같은 정의(RGB [0,1], LPIPS alex, L2 = ‖δ‖₂). 골든 = quality_confirm20 τ0.65/0.65 행(20장, PSNR 은 평균 MSE 로 낸 값) | 화질: PSNR·SSIM↑ LPIPS·L2↓ |
| 1 | ISM · CIDR (IR-SE50) | 소스 ↔ 보호본 합성 | ISM = cos(x, G(x_adv)), CIDR = max(0, 1 − L(x,G(x))/L(x,G(x_adv))), L = 1−cos, pdbench 함수 직접 호출. ArcFace antelopev2 교차검증은 보고서·json 에만 | ISM↓ CIDR↑ |
| 2 | PSNR · SSIM | clean 합성 ↔ 보호본 합성 | score_all 표 B 그대로(크기가 다르면 보호본을 clean 크기로) | 둘 다 ↓ |
| 3 | ArcFace · VGG-Face 코사인 | 소스 ↔ 보호본 합성 | cos(FR(소스), FR(보호본 합성)), FR = score_swapsim 절차. **D5 = 소스 기준으로 확정**(clean 기준 arc_cc·vgg_cc 는 json·csv 에 참고로만) | ↓ |
| 보조 | L∞ · >8/255 · 피부|d| | 소스 vs 보호본 | `(np.abs(a−b) > 8).mean()`, 국소σ<2 & 60<밝기<230 화소의 평균 |δ| — 보호본 그리드에 흐린 줄로만 | — |

## τ별 비용을 판단한 근거

"비용" = 그 τ에 도달하는 데 필요한 섭동량(화질 대가)이다. 연산 시간은 τ와 무관하다 — bsearch 10 × 최대 800스텝이 고정이고,
tau_deep_256의 여섯 칸은 모두 5장에 86~90분(Blackwell, 장당 약 1,072초)이 걸렸다.

자료: 다른 세션의 tau_deep_256(6칸 × 5장, bsearch 10, 나머지 설정은 B_k4m25와 동일) + B_k4m25 0.65/0.65(같은 5장). 새로 돌린 것은 없다.
모든 장이 목표에 정확히 착지했다(s_vae는 τ_vae ± 0.001, s_id ≤ τ_id). 그래서 섭동량은 실패한 시도의 크기가 아니라 그 τ의 가격이다.

장별 보호본 PSNR(dB) / >8/255:

| τ_vae / τ_id | img02 | img09 | img11 | img17 | img38 |
|---|---|---|---|---|---|
| 0.65 / 0.65 | 43.4 / 0.28% | 45.3 / 0.06% | 47.6 / 0.02% | 45.7 / 0.04% | 46.3 / 0.05% |
| 0.65 / 0.35 | 42.5 / 0.58% | 44.2 / 0.20% | 46.8 / 0.03% | 45.2 / 0.09% | 45.5 / 0.15% |
| 0.50 / 0.65 | 39.2 / 1.94% | 41.9 / 0.42% | 43.9 / 0.11% | 42.7 / 0.30% | 43.3 / 0.20% |
| 0.35 / 0.65 | 35.4 / 7.33% | 38.1 / 2.63% | 40.0 / 1.30% | 39.0 / 2.20% | 40.5 / 0.93% |
| 0.35 / 0.35 | 35.1 / 7.88% | 37.7 / 3.05% | 39.7 / 1.53% | 38.8 / 2.33% | 40.2 / 1.17% |

- **τ_vae 0.65→0.50(−0.15):** 다섯 장 모두 −3.0~−4.2 dB. bsearch가 고른 c도 평균 34 → 80 → 182(0.35)로 뛴다. VAE 제약이 c를 끌어올린다.
- **τ_id 0.65→0.35(−0.30):** 다섯 장 모두 −0.5~−1.1 dB, c는 그대로(평균 32).
- 0.1당으로 환산하면 τ_vae 약 2.3 dB, τ_id 약 0.3 dB다. **τ_vae가 약 8배 비싸고, 이 순서는 다섯 장 모두에서 같다.**
- **1% 선은 장마다 다르다.** img02는 0.50에서 이미 1.94%이고 img38은 0.35에서도 0.93%다. v2의 "0.50과 0.35 사이"는 5장 평균을 두 점 사이에서 보간한 값이다.
- **안 잰 곳:** τ_vae 0.65에서 τ_id < 0.35, τ_vae 0.65~0.50 사이.
- **>8/255는 대리 지표다.** tau_deep_256 RESULT는 확대 그리드에서 0.65/0.65부터 노이즈가 보인다고 적었고, combo_grid 전체 보기 판정(사용자)은 0.65/0.65까지 안 보인다였다. 가시성은 사용자 육안으로 정한다.
- **1장 파일럿의 한계:** 축의 상대 비용은 장마다 같지만 경계의 절대 위치는 장마다 다르다. 그래서 0단계는 후보를 고르는 데까지만 쓰고, 채택은 1단계 20장 확인 뒤에 한다.

## 이미지 선정 — img00000025 (D8)

조건: (1) 8개 모델 모두 원본 합성이 소스 신원을 담는다(IR-SE50 ≥ 0.322 그리고 ArcFace ≥ 0.238, FAR 0.1%),
(2) τ 튜닝 풀(`val/ids50.txt`)에 속한다, (3) B_k4m25 자산이 있어 0.65/0.65를 재사용할 수 있다,
(4) 섭동이 잘 보이는 쪽(최악 조건)이고 피부 면적이 판정에 충분하다.

cos(소스, 원본 합성), IR-SE50 / ArcFace (`*` = 임계 미달). DiT·SimSwap 값은 `paper_cidr_256_perimage.csv`에서, 나머지 5모델 값은 11-11에 CPU로 새로 채점했다(`results/clean_valid_gd256.csv`, 스크립트 `clean_valid_gd256.py`):

| 이미지 | klein9b | qwen2511 | simswap | blendswap | uniface | instantid | diffswap | diffface |
|---|---|---|---|---|---|---|---|---|
| **img25** | .69/.52 | .57/.62 | .55/.53 | .61/.60 | .78/.67 | .55/.74 | .40/.34 | .57/.57 |
| img02 | .45/.57 | .54/.63 | .47/.53 | .48/.61 | .69/.45 | .33/.52 | .32/.32* | .50/.33 |
| img09 | .46/.21* | .49/.47 | .64/.44 | .60/.59 | .75/.34 | .66/.67 | .18/.19* | .69/.49 |
| img11 | .66/.18* | .57/.61 | .58/.50 | .52/.60 | .81/.42 | .55/.58 | .52/.34 | .57/.48 |
| img17 | .69/.48 | .64/.43 | .42/.23* | .46/.54 | .77/.63 | .38/.42 | .19/.22* | .40/.32 |
| img38 | .53/.51 | .68/.62 | .42/.49 | .54/.64 | .60/.42 | .25*/.48 | −.01/.11* | .48/.44 |
| img28 | .59/.43 | .27/.16* | .72/.58 | .59/.66 | .73/.60 | .44/.56 | .18/.22* | .71/.65 |
| img47 | .50/.43 | .51/.49 | .66/.43 | .56/.69 | .76/.55 | .57/.69 | .34/.36 | .62/.45 |

- tau_deep_256의 다섯 장(02·09·11·17·38)은 모두 최소 한 모델에서 탈락하거나 경계에 걸린다. 그래서 그 칸들을 재사용하지 않는다.
- combo_grid 3장 가운데 img28(qwen2511·DiffSwap 탈락)과 img09(klein9b·DiffSwap 탈락)는 쓸 수 없다.
- **img47은 8개 모델 모두 통과한다**(DiffSwap IR-SE50 .34로 경계).
  - 장점: 사용자가 본 combo_grid를 0.65 아래로 그대로 이어 볼 수 있다. B_k4m25(bsearch 10, 시드 14730)와 combo(bsearch 40, 시드 9730)의 0.65/0.65가 PSNR 46.9/47.0, L2 1.97/1.95로 같다.
  - 단점: 섭동이 잘 안 보이는 쉬운 이미지라(PSNR 46.9 대 img25 43.9, 평탄 피부 2%) 가시성을 관대하게 판정하게 된다.
  - 그래서 이 장은 대안으로 둔다(사용자 결정 D8).
- img25는 eot_ablate 목록의 k = 10이다. 실효 시드는 7730 + 1000·10 = **17730**이고, B_k4m25 0.65/0.65는 PSNR 43.9, >8/255 0.18%, 피부 |d| 0.68(면적 20%)이다. B_k4m25 후보(06·10·12·16·19·25) 가운데 섭동이 가장 크다.
- 타깃은 img00029973이다. 얼굴 문신이 있어 모든 합성에 남는데, 칸 사이에서 일정하므로 비교에는 영향이 없다.
- 대안: img00000047(combo_grid 연속, 위), img00000016(최소 IR-SE50 .44, 피부 15%), img00000010(.38, 피부 7%).
- 가시성 판정은 최악 조건에서 한다는 사용자 원칙(memory judgment-image-selection)에 따라 섭동이 가장 큰 img25를 권한다.
- 대조표: `scratchpad/sel/img25_clean_sheet.png`(8모델 원본 합성), `alt_clean_sheet.png`(대안 3장)

## 0단계 격자

τ_vae {0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35} × τ_id {0.65, 0.50, 0.35, 0.20, 0.05} = 35칸. 태그는 `V065_I065` … `V035_I005`이다.
- τ_vae는 한 단(0.05)에 약 1.1 dB가 들어 촘촘히 둔다. 0.35 행은 확실히 보이는 쪽 기준이다(tau_deep_256 E 권장점).
- τ_id는 싸므로 0.15 간격으로 0.05까지 내린다. 양수라 s1의 음수 체제가 아니다. GAN·Diff에서 ID 항이 주 레버라는 가설(핸드오프 §1)을 여기서 시험한다.
- 0.65/0.65 = B_k4m25 `img00000025` 재사용. 나머지 34칸은 새로 공격한다.
- 공격 34회 × 약 18분 = Blackwell 약 10.2시간(+원격 동등성 검증 1회 18분).

## 0단계 판정 규칙 (미리 정함, 1장용)

1. **가시성:** 보호본 그리드(전체·확대)를 사용자가 육안으로 판정한다. >8/255 1%는 보조 지표다.
2. **방어:** 칸마다 모델별 CIDR(IR-SE50)과 계열 평균(DiT 2 · GAN 3 · Diff 3)을 낸다. 2·3군도 함께 싣는다. 모델별 스왑 그리드(35칸 + clean)로 "다른 사람으로 보이는가"를 육안 판정한다.
3. **후보:** 노이즈가 안 보이는 칸 가운데 어느 계열의 평균 CIDR이 0.65/0.65보다 0.03 이상 높은 칸. 계열마다 최대 2칸까지 고른다.
4. **채택은 하지 않는다:** 1장이라 후보만 낸다. 후보가 있으면 1단계(20장, B_k4m25와 짝지은 ΔISM 95% CI)로 확인한다. 후보가 없으면 0.65/0.65를 유지한다.
5. **계열마다 결과가 다르면** 그대로 보고하고, τ를 하나로 갈지 계열별로 갈지는 사용자가 정한다.

## 결정 사항

| # | 내용 | 기본값 | 상태 |
|---|---|---|---|
| D4 | 투입 방식 | 지금 빈 Blackwell에 공격을 띄우고, 로컬은 A2 DiffFace가 끝난 GPU부터(GPU0 02시경, GPU1 07시 이후) GAN·Diff 스왑과 남은 공격에 쓴다. 남의 작업 옆에 끼워 넣지 않는다 | **확정** (사용자 11-11 "blackwell 이용해서") — 공격은 Blackwell 단독, 로컬은 스왑만 |
| D5 | 3군 정의 | cos(clean 합성, 보호본 합성) | **확정(사용자 11-12): 소스 기준 cos(FR(소스), FR(보호본 합성))** + 0줄(소스 vs 보호본 PSNR·SSIM·LPIPS·L2) 추가 |
| D7 | 격자 | 7×5 (위) | 기본값으로 실행 |
| D8 | 이미지 | img00000025 | 미답 — 권고값으로 실행. img47 이 필요하면 별도 34회(약 7시간) |
| D2·D3·D6 | 본실험 세트·시드 재사용·해상도 | v2와 같음 | 반영 |

## Global Constraints

- 공격 설정(τ 외 고정, eot_ablate B_k4m25와 같음): `eps 8.0`(초기화 반경) · `eot_k 4` · `eot_min 0.25` · `steps 800` · `bsearch 10` · `c_init 1000` · `lr 0.003` · `es_patience 8` · `es_tol 0.005` · `log_steps 0` · `r50_only` · `w_vae 1.0` · `w_id 1.0` · 입력 `src256/celeba`.
- **시드 `17730`**(img25의 B_k4m25 실효 시드, run_pool의 k = 0). preflight must_match에서 seed만 빼고 `manual.A5`에 근거를 적는다.
- 짝: `csv/clean_celeba.csv`의 img00000025 행(타깃 img00029973)만 쓴다. 바이트 그대로 1행 CSV를 만들고 CRLF는 `tr -d '\r'`로 처리한다.
- 원본 러너·방어 코드는 수정하지 않는다. 복사본은 `runs/tau_lo256/` 아래에 둔다.
- 모든 python에 `PYTHONNOUSERSITE=1`. 버전 미고정 설치는 금지한다.
- 결과를 덮어쓰지 않는다. 스크립트는 출력이 있으면 거부한다.
- GPU는 `nvidia-smi --query-compute-apps`로 확인한 뒤 쓴다. 남의 작업이 있는 GPU는 건드리지 않는다. run_pool 로컬 워커에는 게이트가 없으므로 `gpus`는 실제로 빈 GPU만 둔다(띄울 때는 `[]`).
- `pgrep`/`pkill` 패턴은 대괄호로 가린다. 원격 런치는 `ssh -n … "… </dev/null >log 2>&1 & exit 0"` 형식을 쓴다.
- 헤드라인은 1군 IR-SE50과 3군 VGG-Face로 낸다. ArcFace는 교차검증용이다(공격 r50, InstantID antelopev2, DiffSwap glint360k가 같은 insightface 계열).
- 채점은 `CUDA_VISIBLE_DEVICES=""`로 CPU에서 돌린다. IR-SE50 체크포인트를 CPU로 읽으려면 `torch.load`에 `map_location="cpu"`를 걸어야 한다(스크립트 안에서 감싼다).
- 2단계(본실험)는 사용자 승인 없이 띄우지 않는다.

## Review Focus

1. **DiffSwap 배치 구성.** `faceswap_portrait.py`는 `DistributedSampler(shuffle=True)`로 순열을 만드는데, 그 순열이 데이터셋 크기로 정해진다. 그리고 `z_src = roll(z,1,0)`으로 배치 이웃의 타깃 잠재를 쓴다. 1장만 넣으면 A2(200쌍)의 배치 구성을 재현할 수 없다.
   → 0단계는 36조건 모두(clean 포함) **1쌍 실행**으로 통일한다. 이때 z_src는 자기 타깃이다. 표본별 잡음 키가 소스 파일명이라 조건마다 파일명을 `img00000025.png`로 같게 둔다. 0단계 DiffSwap 절대값은 A2·본실험과 비교하지 않는다. 1단계·2단계는 v2의 200쌍 치환 방식을 쓴다.
2. **DiffFace 시드.** seed 404를 실행 시작에 한 번만 건다. → 조건마다 1쌍 실행으로 돌리고, clean은 두 번 돌려 ≤2/255로 같은지 확인한다.
3. **DiT 스왑 엔진 차이.** tau_deep_256의 clean 스왑은 본실험 clean과 같은 짝인데도 다르다(klein9b 평균 |Δ| 10~29/255, qwen2511 5~10/255). → 0단계 DiT 스왑은 `run_cidr_cells.py`로 새로 만들고, 0.65/0.65 칸이 eot_ablate의 B_k4m25 스왑과 같은지 대조한다. tau_deep_256 스왑은 섞지 않는다.
4. **보호본 합성에서 얼굴 검출 실패.** → 표의 칸에 "검출 실패"를 그대로 적고 0으로 메우지 않는다.
5. **출력 해상도가 모델마다 다름**(DiffSwap 512). → 2군은 같은 모델 안에서만 비교하고, 크기가 다르면 보호본을 clean 크기로 맞춘다(score_all 표 B 그대로).

---

## 파일 구조

```
exp256/runs/tau_lo256/
  config.json  ids_main.txt(img00000025)  ids_pilot.txt(같음)  pair1.csv(정본 1행)
  check_t1.py            T1 확인 스크립트
  swap_lo.sh             GAN·Diff 6모델 × 36조건 스왑 (모델별 함수)
  score_lo_g1.py         1군 + ArcFace 교차 + 가시성 (comfy env)
  score_lo_g23.py        2·3군 (frscore env)
  make_lo_grid.py        보호본 그리드(전체·확대·차분) + 모델별 스왑 그리드 (make_combo_grid.py 복사·일반화)
  out/{pilot,main}/<칸>/img00000025.{png,json}   swaps/<모델>/<조건>/img00000025.png   grids/  logs/
```

## Task T1: config · 확인 · preflight

- [ ] **Step 1: `check_t1.py`를 먼저 쓴다** → 다음을 assert한다.
  - `pair1.csv` 데이터 행 == 정본의 img00000025 행(바이트 동일)
  - `config.cells` 35개의 (τ_vae, τ_id)가 격자와 같고, 첫 칸이 `V065_I065`다
  - `config.common`이 eot_ablate `common`과 같다(τ·seed 제외), `eot_k = 4`, `seed = 17730`
  - `out/pilot/V065_I065/img00000025.json`(B_k4m25 사본)의 `s_vae ≤ 0.651`, `s_id ≤ 0.651`
  - 처음엔 FAIL을 확인한다.
- [ ] **Step 2: 파일을 만든다.**
  - config: `reference` = eot_ablate(must_match 11개 = seed를 뺀 v2 목록)
  - `remote` = main_c065와 같고 `root`만 `/home/deepfake/exp256_assist/tau_lo256`
  - `swap_models: ["klein9b","qwen2511"]`
  - `pilot.cells: ["V065_I065"]`
  - B_k4m25의 img00000025 png·json을 `out/pilot/V065_I065/`와 `out/main/V065_I065/`에 `cp -p`로 복사하고 `provenance.tsv`에 출처를 적는다.
  - 확인: `check_t1.py` → `ALL PASS`
- [ ] **Step 3: preflight** — `preflight.py runs/tau_lo256/config.json main` → 자동 항목 PASS, manual(A3 양수 τ_id, A5 시드, B3 1장 파일럿, F1 1장·256 한정) 기재

## Task T2: 공격 34회 (Blackwell)

- [ ] **Step 1: 띄우기 직전 확인** — Blackwell `nvidia-smi` 0 MiB이고, `ps`에서 `exp256_assist` 아래 다른 실험이 없다. config `gpus: []`.
- [ ] **Step 2: dry run** — `run_pool.py runs/tau_lo256/config.json main --dry` → 작업 34개(V065_I065는 이미 있음), `--seed 17730`
- [ ] **Step 3: 실행** — `supervise.sh`에서 run_cells를 run_pool로 바꾼 복사본 `supervise_pool.sh`로 띄운다. 원격 동등성 검증(0.65/0.65 재생성, L2 상대차 ≤5%)이 첫 작업으로 통과해야 한다.
- [ ] **Step 4: 완료 확인** — 35/35, 전부 viol=0, s_vae·s_id 착지값 표, 칸별 L2·PSNR·>8/255

## Task T3: 스왑 8모델 × 36조건

- [ ] **DiT** — `run_cidr_cells.py runs/tau_lo256/config.json main klein9b` / `… qwen2511`(Blackwell, clean 포함). 확인: V065_I065 ↔ `runs/eot_ablate/swaps/<m>/B_k4m25/img00000025` 최대 |Δ| 보고
- [ ] **UniFace(CPU)** — A2 `driver_uniface.sh`와 같은 호출에 `PAIRS_CSV=pair1.csv`, `SRC_OVERRIDE_DIR=out/main/<칸>`. clean은 A2 clean과 대조해 0/255여야 한다. 공격이 끝나는 대로 바로 돌릴 수 있다.
- [ ] **SimSwap·BlendSwap·InstantID(GPU, 남의 작업 없는 GPU)** — A1 `driver_v2.sh`·`driver_v3_iid.sh`와 같은 호출. clean 재실행은 A1 clean과 비교해 ≤1/255(InstantID ≤2/255)여야 한다.
- [ ] **DiffSwap** — 조건마다 전용 작업 폴더에 1쌍(`source/img00000025.png`, `target/img00000025.png`)을 두고 A2 드라이버와 같은 env·`dfs_seed` 복사본으로 실행한다. 로그 `1:1 페어 1쌍`. clean은 두 번 돌려 0/255
- [ ] **DiffFace** — 조건마다 `swap_runners/swap_dfface_pair.sh pair1.csv <src> swaps/diffface/<조건> <gpu>`. out 폴더 이름이 `/tmp/dfio_pair_<이름>`이 되므로 A2(`out_<cond>_k<k>`)와 겹치지 않게 `lo_<조건>`으로 한다. clean ×2 ≤2/255

시간(추정): DiT 약 1시간(Blackwell). DiffFace 37회 × 약 2.5분 ≈ 1.5시간, DiffSwap 37회 × 약 1.5분 ≈ 1시간, GAN·InstantID 약 20분, UniFace CPU 수 분.

## Task T4: 채점 · 그리드 · 보고 → 사용자 육안 판정

- [ ] **Step 1: 채점기 골든 테스트**
  - `score_lo_g1.py`의 simswap clean img00000025 irse_loss가 `paper_cidr_256_perimage.csv` 값과 ±1e-4로 같아야 한다.
  - `score_lo_g23.py`의 `fr_embs`·`pix_metrics`는 v2 Task A2의 6개 테스트(swapsim_c20 klein9b 0.8500/0.9007 포함)를 그대로 통과해야 한다.
- [ ] **Step 2: 채점** — 36조건 × 8모델 → `results/tau_lo256_g1.{md,json,csv}`, `results/tau_lo256_g23.{md,json,csv}` (덮어쓰기 거부)
- [ ] **Step 3: 그리드**
  - `grids/prot_{full,zoom,diff}.png`: 7×5, 칸 글자는 L2/L∞, PSNR, >8%
  - `grids/swap_<모델>.png`: 8장. 소스·타깃·clean 합성 + 35칸, 칸 글자는 ISM_IRSE·CIDR
  - `grids/cidr_family.png`: 계열별 CIDR 7×5 표
- [ ] **Step 4: 보고서** `results/tau_lo256.md` — 판정 규칙 2·3을 자동 적용한 후보 표시. 가시성 칸은 사용자 판정용으로 비워 둔다. 메일로 그리드를 보내고 **사용자 육안 판정을 받는다.**

## Task T5: 1단계 — 후보 τ 20장 확인 (사용자가 후보를 고른 뒤)

- confirm20(= eot_ablate `ids_main.txt`) 20장, 같은 순서(B_k4m25와 시드 정합), 후보 칸 1~2개 × 8모델.
- DiT는 run_cidr_cells, 쌍마다 독립인 4모델은 A1/A2 호출, DiffSwap은 200쌍 치환 실행, DiffFace는 A2 조각 k0·k1 치환(v2 Task C2 그대로).
- 이때 v2 Part A의 공용 채점기·드라이버를 만든다(200쌍 본실험에서 그대로 쓴다).
- 짝지은 ΔISM 95% CI(B_k4m25 대비, 계열별)를 보고하고 τ를 확정한 뒤 **2단계 승인을 요청한다.**

## 2단계 — 본실험 200쌍 (승인 후)

v2 Part D와 같다. ids_main 앞 20줄을 confirm20 순서로 둬 시드를 맞추고 1단계 20장을 재사용한다.

## 일정 (11-11 15:30 기준, D4 기본값일 때)

| 장치 | 지금 | 비는 시점 |
|---|---|---|
| Blackwell | 비어 있음(0 MiB) | — |
| GPU0·GPU1 | A2 DiffFace(남은 조각 34개: init·anti·o800e12·o200e8은 두 작업자가 나눠 돌고, cmua 8조각은 GPU1 작업자만 돈다. 조각당 약 45분) | GPU0 02시경, GPU1 07시 이후 |

| 일 | 시간 | 끝(16시 시작 시) |
|---|---|---|
| 공격 34회 + 동등성 1회 | Blackwell 약 10.5시간 | 11-12 02:30 |
| DiT 스왑 | Blackwell 약 1시간 | 03:30 |
| GAN·Diff 스왑 | GPU0(공격이 끝난 02:30~) 약 2.5시간 | 05:00 |
| 채점·그리드·보고 | CPU 약 1시간 | **06:00** |

로컬을 지금 쓰면(D4 대안: 남의 작업 옆 빈 메모리 12 GB에 공격 6 GB씩) 공격이 세 장치로 약 4.5시간에 끝난다. DiT·GAN 결과는 오늘 밤에 나오지만 DiffFace 스왑(37 GB)은 여전히 GPU0이 비는 02시 이후다.

## 해석 주의 (보고서에 그대로 싣는다)

- 1장이다. 방향과 후보만 본다. 경계의 절대 위치는 장마다 다르다(비용 근거 표: 1% 선이 img02는 0.50 전, img38은 0.35 근처).
- img00000025는 τ 튜닝 풀 이미지다. 헤드라인은 2단계 200장(+ test150)으로 낸다.
- 0단계 DiffSwap은 1쌍 구성이라 A2·본실험의 DiffSwap 값과 비교하지 않는다.
- **DiffSwap은 원본 합성부터 약하다.** 정본 200장 중 138장(69%)이 cos(소스, clean 합성) 임계 미달이고, 8개 모델 모두 유효한 장은 58장(29%)이다(튜닝 풀 17/50, test150 41/150).
  confirm20에서도 10장이 DiffSwap에서 탈락한다(8개 모델 모두 유효 9/20). 1단계·2단계 DiffSwap 표에는 논문 CIDR(필터 없음)과 함께 유효 장수 n을 싣는다.
- 무계라 섭동량이 비교군보다 크다. 깊은 칸은 더 크다. 예산을 맞춘 비교라고 쓰지 않는다.
- tau_deep_256 RESULT의 DiT 결론(Qwen은 CIDR이 올라도 육안으로는 그대로)은 다른 스왑 엔진 출력에서 나왔다(Review Focus 3). 이번 파일럿의 DiT 결과와 직접 섞지 않는다.
- "0.65는 격자 모서리이니 더 내리면 계속 오른다"는 예측은 11-03에 한 번 틀렸다. 0단계는 그 예측을 재는 것이다.

## 실행 기록 (11-11)

사용자 "어어 blackwell 이용해서 파일럿 실험 띄워줘"(11-11 17:3x) → D4 확정. D5·D8 은 답이 없어 권고값으로 진행했다(위 결정 표).

| 시각 | 일 | 결과 |
|---|---|---|
| 17:40 | T1 `check_t1.py` 먼저 FAIL 7건 확인 → 파일 생성(`make_cfg.py`가 config 생성, B_k4m25 사본 `cp -p`, `provenance.tsv`) | ALL PASS 30항목 |
| 17:42 | `preflight.py … main` | 통과 (`checklist_main_1111_174217.md`). E2 는 `gpus: []` 라 무의미 — Blackwell 은 직접 확인(2 MiB, 프로세스 0, `exp256_assist` 아래 다른 실험 없음) |
| 17:43 | `supervise_pool.sh`(이 폴더, run_pool 감시자) 실행 | 원격 준비 md5 일치 |
| 17:55 | 원격 동등성: V065_I065 를 시드 17730 으로 Blackwell 재생성 | L2 2.7927/2.7616(상대차 1.11%), s_vae .6497/.6500, s_id .6478/.6317, viol 0, **731초** → 통과. 공격 시작 |
| 17:48 | `swap_lo.sh cpu`(UniFace) | clean ↔ A2 clean **0/255**, V065_I065 완료 |
| 17:50 | `swap_lo.sh 0`, `swap_lo.sh 1` | 각 GPU 가 빌 때까지 대기(게이트 아래) |
| 17:50 | `dit_after_attack.sh` | 공격 DONE 뒤 klein9b → qwen2511 (run_cidr_cells) |
| 18:03 | `final_chain.sh` | 모든 스왑 뒤 채점 → 그리드 → `results/tau_lo256.md` → 메일(그리드 첨부) |
| 22:52 | 사용자 "메모리가 많이 남으니까 한번에 같이 돌려도 되지 않을까?" → 측정: 256 공격 1개는 300W 중 150~185W·GPU 35~70%·파이썬 1코어(107%) — 1024 와 달리 전력 상한에 안 닿는다. `bw_extra.py 1`, `bw_extra.py 2` 추가(run_pool 은 그대로, 남은 칸을 뒤에서부터, 같은 명령·같은 args 검증·덮어쓰기 금지·원격 폴더 out/x<N> 분리) | 3개 동시 228W·GPU 92~95%·클럭 2250MHz(단독 2280). 첫 두 칸 1411·1421초(단독 평균 838초) → 처리량 약 1.8배, 공격 종료 예상 02시 → 00:45경 |
| 23:49 | 사용자 "위에서 말했던 평가지표까지 적용해서 해줘" → `make_lo_grid.py` 수정: 합성 그리드 칸마다 1군 ISM·CIDR / 2군 PSNR·SSIM / 3군 ArcF·VGGF(clean 합성 기준) / 소스 기준 3군(흐리게), 계열×지표 요약 `metrics_family.png` 추가, 보고서에 모델별 2·3군 표 추가. 대기 중이던 `final_chain.sh` 는 멈추고(대기 루프, 한 일 없음) 메일 첨부에 metrics_family 를 넣은 사본 `final_chain2.sh` 로 다시 띄움 | 부분 데이터(UniFace 23칸)로 채점→그리드→보고서 시험 통과, 첨부 4.1 MB |
| 11-12 00:2x | 사용자가 지표 구성을 0~3줄로 확정(위 지표 표). `score_lo_g23.py` 에 0줄(prot_q, LPIPS alex) 추가·골든 2개 추가(8/8 통과), 그리드 칸 글자를 0~3줄로, 3줄은 소스 기준으로, `metrics_family.png` 에 0줄 행 추가, 보고서 3·5절 교체 | 부분 데이터(31칸)로 다시 통과 |

계획과 달라진 점:
- `supervise_pool.sh` 는 `exp256/` 이 아니라 `runs/tau_lo256/` 에 두었다(Global Constraints "복사본은 실험 폴더"). 원본 supervise.sh 와 다른 점 하나: 원격 준비·동등성 실패는 재시작해도 같으므로 재시작하지 않고 멈춘다.
- GAN·Diff 스왑 GPU 게이트: 그 GPU 에 연산 프로세스 0개·사용 < 1000 MiB·A2 작업자(`dff_worker*.sh <GPU>`) 없음이 **10분 연속**이어야 처음 잡는다(A2 조각 사이 몇 초 빈틈에 끼어들지 않기 위해). 잡은 뒤 남의 프로세스를 보면 다시 10분. (모델, 조건)마다 mkdir 잠금이라 GPU1 작업자가 늦게 합류해도 겹치지 않는다. GPU 를 기다리는 동안에는 잠금을 쥐지 않는다.
- UniFace 는 `CUDA_VISIBLE_DEVICES=""` 로 GPU 를 아예 가렸다(A2 도 ORT CUDA EP 로드 실패로 CPU). clean 이 A2 와 0/255 로 같다.
- DiffSwap 블록은 A2 드라이버처럼 `PYTHONNOUSERSITE` 를 걸지 않았다 — 내부 MTCNN 보정이 blendface env(py3.10)를 하위 프로세스로 부르는데 A2 가 그 조건에서 돌았다. diffswap_env 자체는 py3.8 이라 `~/.local/lib/python3.10` 과 무관하다.
- 채점기 골든: 1군 4/4, 2·3군 6/6 통과. 단 ArcFace 골든(GPU 산출)은 CPU ORT 와 장별 차가 있어 허용치를 1e-4 → **2e-3 으로 명시적으로** 넓혔다 — simswap 24장 실측 |차| 중앙 4.4e-4·최대 1.5e-3·평균 +5e-6. IR-SE50(주지표)은 3.9e-6 차로 1e-4 그대로.
- 3군은 D5 두 정의를 모두 낸다: clean 기준 `arc_cc·vgg_cc`(기본), 소스 기준 `arc_sp·vgg_sp`(대안).

진행 확인:
- 공격: `runs/tau_lo256/out/main/run.log`, `provenance.tsv`(칸별 L2·viol·s), `supervisor.log`
- 스왑: `runs/tau_lo256/logs/swap_lo_{0,1,cpu}.log`, `dit_chain.log` · 최종: `logs/final_chain.log`(`final_chain2.sh`)

예상(18:11 갱신): 첫 칸 V065_I050 이 968초(동등성 731초보다 길다)라 공격 34회 × 약 16분 → 11-12 03~04시. DiT 스왑 약 1~1.5시간.
GAN·Diff 스왑은 GPU0 의 A2 작업자가 끝나는 01~02시경 시작해 끝난 칸부터 따라간다 → 보고서·메일 07시 전후.
첫 칸 반입 확인: V065_I050 args seed 17730·τ .65/.50 일치, s_vae .650·s_id .499(정확히 착지), viol 0, L2 2.903·L∞ 19·PSNR 43.6.

### 완료 (11-12)

- 공격 35/35칸 viol 0 (01:05 DONE) · DiT 스왑 01:58 · GAN·Diff 스왑 05:05 · 채점·그리드·보고서·메일 05:19.
- 8모델 평균 CIDR(IR-SE50): 기준 V065_I065 0.152 → **V065_I005 0.252** (PSNR 43.9→42.1, LPIPS .0055→.0076, >8/255 0.18→0.64%). 최고 V040_I005 0.261 은 PSNR 37.2·LPIPS .047.
- GAN·Diff 는 τ_id 가 손잡이(τ_vae 는 거의 무효), DiT 는 τ_vae 가 손잡이. τ_id 이득은 섭동량으로 설명 안 됨: V050_I065(L2 4.26) GAN .121 vs V065_I005(L2 3.47) GAN .276.
- 재현성 주의: klein9b 같은 입력(md5 일치)·같은 시드인데 eot_ablate 11-06 출력과 다름(|Δ| 평균 20.7, CIDR .528 vs 새 .459). 새 clean 은 표준 clean 과 0/255 일치 → 이번 36장은 한 엔진. DiffFace clean↔clean_r2 IR-SE50 ISM 차 0.004.
- **사용자 육안 판정(11-12): "원본 합성이랑 보호본 합성이랑 차이가 안 난다"** — 1순위 기준 미달. 내 확인도 같다(simswap·klein9b 그리드 35칸 전부 같은 사람).
  - 2줄: GAN·Diff 는 clean↔보호본 합성 PSNR 35~44 dB·SSIM ≥ 0.97(사실상 같은 그림). DiT 는 22~33 dB 지만 생성 세부 차이일 뿐 같은 사람.
  - IR-SE50 FAR 0.1% 임계(0.322) 아래로 떨어진 보호본 합성 **0/280** → 인식기도 전부 소스 본인으로 판정(PSR 0%). ArcFace(antelopev2, 0.238)는 22/280(klein9b 12·DiffSwap 8·BlendSwap 2).
  - CIDR 상승(.152→.252)은 임계 아래 미세 이동이다. 예: uniface ISM .776→.698 이 CIDR .26.
  - 따라서 V065_I005 권고는 CIDR 기준일 뿐이다. 1순위 기준으로는 35칸 모두 미달이며, T5 는 방향 결정 전까지 보류한다.

## T5 실행 기록 (11-12) — 후보 τ 0.35/0.05

사용자 "어어 0.35, 0.05로 진행해서 지표랑 그리드 뽑아줘"(11-12 16:4x) → T5 를 후보 1칸(V035_I005)으로 실행. 2단계(200쌍)는 여전히 승인 필요.

- 런 `runs/t5_v035i005` (config·make_cfg·preflight 통과 `checklist_main_1112_165405.md`).
- 공격: confirm20 20장, seed 7730+1000k. 기준 V065_I065 = eot_ablate B_k4m25 20장 사본. img25 의 V035_I005 = tau_lo256 사본(같은 시드 17730).
  새 공격 19회는 Blackwell 3개 동시(run_pool 1 + bw_extra 2, 동등성 통과 뒤 투입).
- 스왑: GAN·Diff 6모델은 `swap_t5.sh` — 장마다 1쌍 실행(tau_lo256 방식), clean·두 칸 동일 조건, DiffFace 만 clean_r2(잡음 바닥).
  로컬 GPU0·1(10분 게이트)·CPU(UniFace). DiT 2모델은 `dit_after_t5.sh`(DONE 뒤 Blackwell run_cidr_cells, clean 포함 재생성).
- 채점·보고·그리드·메일: `final_t5.sh` → `score_t5.py`(score_matrix256 복사본, 골든 6/6 통과) → `report_t5.py`
  (육안 → PSR(EER/FAR1%/FAR0.1%, clean 병기) → 0~3줄 → 짝지은 ΔISM 95% CI) → `tools/make_grid5.py`(5열 정본) → 메일.
- 산출: `results/t5_v035i005.md`, `results/t5_v035i005/`(장별 csv), `runs/t5_v035i005/grids/`. 예상 완료 11-12 20:30~21:00.

### T5 완료 (11-12 21:15)

- 공격 19회 + 사본 21장, 후보 20/20 착지(s_vae 0.349~0.350, s_id −0.068~0.047, viol 최대 7e-6). 스왑 8모델 × 3조건 × 20장 전부, DiffFace clean_r2 20장. 채점 골든 ALL PASS, 그리드 36장, 메일 발송.
- 0줄: PSNR 45.74 → 38.13 (장별 34.9~42.4), LPIPS .0082 → .0532, L∞ 중앙 17 → 34. 보호본 소스에 잔무늬가 눈에 보인다.
- PSR(IR-SE50 FAR0.1%, clean/기준/후보 %): blendswap 0/5/30 · instantid 10/20/45 · diffswap 45/55/85 · klein9b 0/5/25 · diffface 0/5/10 · qwen2511 5/5/10 · simswap 0/0/0 · uniface 0/0/0.
- 1줄: 8모델 평균 CIDR .093 → .235, 짝지은 ΔISM −0.088 [−0.102, −0.074] (n=20, 8모델 모두 CI 가 0 아래).
- 2줄: GAN·Diff clean↔후보 합성 PSNR 32.8~39.0 dB(DiffFace 재실행 잡음 바닥 36.2 dB), DiT 23.0~25.7 dB.
- 내 육안(사용자 판정 전): GAN 은 같은 그림, InstantID·klein9b 는 일부 장에서 얼굴 형태가 달라짐. 사용자 판정 대기.
- 전이(보호본 자체, n=20): r50 cos .012(공격 인코더) · antelopev2 .375 · IR-SE50 .898(최소 .837) — 신원 섭동이 IR-SE 계열로 거의 옮겨 가지 않는다.
- 정정: 보고서 8절 "PSNR ~35" 는 채점 전 문구 → 실측으로 고침(발송본 사본 `runs/t5_v035i005/.t5_v035i005.md.mailed_1112`).

### T5 사용자 육안 판정 (11-13)

- **"실제 그리드 보니까 교란이 된 거처럼 보이지가 않아"** → V035_I005 기각. 256 에서도 τ 축(τ_vae·τ_id) 소진.
- 보조: td256 의 klein9b "육안 통과" 5장(img02·09·11·17·38)을 T5(표준 엔진, τ_id 더 깊음)와 비교 → T5 는 clean↔후보 같은 사람.
  td256 clean 합성 자체가 표준 엔진과 달라 그 통과는 재현 안 됨(정본 5열 비교 그리드 `runs/t5_v035i005/grids/td256_cmp/`).
- InstantID 는 소스에서 antelopev2 임베딩만 쓰는데, 보호본의 antelopev2 cos 가 평균 .375 까지 내려가도 합성은 같은 사람으로 보인다
  → 인식기 점수 하락(3줄 ArcF .617→.207, PSR 60%)이 지각되는 신원 변화로 이어지지 않는다. 전이 보강(IRSE-101)만으로 육안 교란을 기대하기 어렵다.
- 다음 방향은 사용자 결정 대기: ① 성공 기준을 인식기(PSR) 중심으로 재정의 ② 표적(디코이) 신원 목적함수 1장 파일럿 ③ 가시 예산 한계 매핑.
