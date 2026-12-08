# 256 τ 경계 파일럿 → GAN·Diffusion 평가 — 실행 계획 (v2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

작성 2026-11-10 · 개정 2026-11-11 (v2: 사용자 요청으로 τ 경계 파일럿을 0단계로 추가. v1 `PLAN_gan_diff_c065b10.md` 를 대체)
상태 **계획만 — 실행 전** · 결정 대기 D4(GPU) · D5(3군 정의) · D7(0단계 격자)

**Goal:** (0단계) 256에서 τ 0.65/0.65가 최적인지, 0.65 아래를 양수 τ_id로 펼친 격자로 확인한다.
(1·2단계) 그렇게 고른 τ의 보호본이 GAN 3종(SimSwap, UniFace, BlendSwap)·Diffusion 3종(DiffFace, DiffSwap, InstantID)에서
신원 합성을 얼마나 막는지 지표 3군으로 잰다.

**Architecture:**
- 0단계 `runs/tau_lo256`은 combo_grid와 같은 3장을 같은 순서(같은 시드)로 쓰고 슬라이드 설정(bsearch 10)을 따른다. τ_vae 5단 × τ_id 5단 = 25칸을 만들고, 칸마다 가시성(섭동 지표 + 사용자 육안)과 방어(DiT 2 + GAN 3 + Diff 3, 지표 3군)를 잰다. 0.65/0.65를 넘는 후보가 나오면 20장으로 확인한다(0단계 b).
- 1단계는 0.65/0.65 기준선인 B_k4m25 20장을 GAN·Diff 6모델로 평가한다. 0단계와 상관없이 필요하므로(0단계 b의 비교 기준이자 τ 유지 시 1단계 그 자체) 0단계와 함께 돌린다.
- 2단계는 승인 후 정본 200쌍으로 간다.
- 채점기와 스왑 드라이버는 실험마다 `paths.json`만 바꿔 쓰는 공용 도구로 만든다.

**Tech Stack:** `attack_cw_unbounded.py`(instantid env) · 스왑 러너 원본(수정 금지) · `run_pool.py`·`run_cells.py`·`run_cidr_cells.py`(기존) ·
채점 comfy env(pdbench IR-SE50, antelopev2), frscore env(skimage SSIM, deepface VGG-Face)

**Spec:** 사용자 요청 2026-11-10(설정 슬라이드 + 지표 3군) · 2026-11-11("0.65 아래를 모른다", "음수 τ_id 7×7 격자는 비교 대상으로 쓰기 어렵다") ·
`results/HANDOFF_gan_diff_attack.md` · `CHECKLIST.md`

---

## 지표 정의 (사용자 요청 → 구현)

| 군 | 요청 | 정의 | 좋은 방향 | 근거 코드 |
|---|---|---|---|---|
| 1 | 소스 vs 보호본 합성: ISM, CIDR | ISM = 평균 cos(x, G(x_adv)), CIDR = 평균 max(0, 1 − L(x,G(x))/L(x,G(x_adv))), L = 1−cos. **주 인코더 IR-SE50**(pdbench 함수 직접 호출), 교차검증 ArcFace antelopev2. 필터 없음 | ISM↓ CIDR↑ | `score_paper_cidr.py` |
| 2 | 원본 합성 vs 보호본 합성: PSNR, SSIM | 같은 타깃의 clean 합성 ↔ 보호본 합성, 전체 프레임 RGB [0,1], PSNR = 10·log10(1/MSE), SSIM = skimage(channel_axis=2, data_range=1) | 둘 다 ↓ | `score_all.py` 표 B |
| 3 | 보호본 합성의 얼굴 신원 인식 유사도: ArcFace, VGGFace | cos(FR(clean 합성), FR(보호본 합성)). ArcFace = antelopev2(det 320, thresh 0.05, 가장 큰 얼굴), VGGFace = deepface VGG-Face(antelopev2 bbox 1.3배 crop → 224, detector skip) | ↓ | `score_swapsim.py` |

가시성(0단계 전용): L2 · L∞ · PSNR(소스 ↔ 보호본) · **>8/255 비율 = `(np.abs(a−b) > 8).mean()` 채널 단위, 전체 이미지**.
combo_grid·s1 그리드와 같은 정의이고, 사용자의 가시성 기준선은 1%다. 화소 단위(채널 최댓값)로 세면 약 2.5배 크게 나오므로 섞지 않는다.

## 0단계를 설계한 근거 (이미 아는 것)

| 자산 | 설정 | 알려주는 것 | 한계 |
|---|---|---|---|
| combo_grid | bsearch 40, 3장(28·09·47), τ 0.85→0.65 양축 | klein9b CIDR은 0.70/0.65와 0.65/0.65에서 가장 높다. 사용자 육안(전체 보기)으로는 0.65/0.65까지 노이즈가 안 보인다 | 0.65 아래 없음. 3장이라 CIDR이 비관 쪽으로 치우친다(순위는 보존) |
| confirm20 | bsearch 40, 20장, 4칸 | 0.70/0.65 → 0.65/0.65 이득이 유의하지 않고, 표4와 qwen2511은 역전됐다(memory tau-turning-point-070) | 한 칸 내려간 비교뿐이고 0.65 아래는 재지 않았다 |
| s1 7×7 | τ_id −0.05~−0.65 | τ_vae 축 경계 | ID 항이 늘 강하게 켜진 다른 체제라 비교할 수 없다(사용자 지적) |
| tau_deep_256 | bsearch 10, 5장(02·09·11·17·38), 6칸 0.50~0.20 | 섭동 단가(아래 표) | 듬성듬성하다. 다른 세션의 DiT 육안 실험이고, 공격은 11-11 07:33에 끝났으며 Qwen 스왑이 진행 중이다 |

tau_deep_256 섭동량 (5장, 2026-11-11 읽기 전용 집계):

| τ_vae / τ_id | L2 | L∞ 중앙 | PSNR | >8/255 (채널) |
|---|---|---|---|---|
| 0.65 / 0.65 (B_k4m25, 같은 5장) | 2.31 | 16 | 45.7 | 0.09% |
| 0.65 / 0.35 | 2.55 | 22 | 44.8 | 0.21% |
| 0.50 / 0.65 | 3.49 | 18 | 42.2 | 0.59% |
| 0.35 / 0.65 | 5.31 | 28 | 38.6 | 2.88% |
| 0.35 / 0.35 | 5.49 | 28 | 38.3 | 3.19% |
| 0.20 / 0.65 | 8.41 | 48 | 34.7 | 9.68% |
| 0.20 / 0.20 | 8.67 | 53 | 34.4 | 10.29% |

- **τ_vae 축은 비싸다.** 0.50에서 0.59%, 0.35에서 2.9%이므로 1% 선은 0.50과 0.35 사이에 있다.
- **τ_id 축은 싸다.** 0.35까지 내려도 0.21%다. 두 축을 함께 깊게 하면 섭동량은 τ_vae가 정한다.
- **bsearch 10과 40은 0.65/0.65에서 같다.** combo_grid 3장에서 bsearch 40(combo_grid)과 bsearch 10(B_k4m25)이 L2 2.00 대 2.02, >8 0.040% 대 0.036%다. 그래서 새 칸을 기존 5×5 그리드 옆에 그대로 붙일 수 있다.

## 0단계 격자 (D7)

**권장 (비대칭):** τ_vae {0.65, 0.60, 0.55, 0.50, 0.45} × τ_id {0.65, 0.55, 0.45, 0.35, 0.25} = 25칸 × 3장 = 공격 75회
- τ_vae는 combo_grid와 같은 0.05 간격으로 1% 선 쪽으로 다가간다.
- τ_id는 0.10 간격으로 0.25까지 간다. 싼 축이고, GAN·Diff에서는 ID 항이 주 레버라는 가설(핸드오프 §1)을 시험하려면 폭이 필요하다.
- 대안 (대칭): {0.65 … 0.45}²를 0.05 간격으로. combo_grid와 모양은 같지만 τ_id가 0.45에서 멈춘다.
- tau_deep_256의 DiT 결과(진행 중)가 먼저 나오면 격자를 줄일 수 있다. 예를 들어 0.50/0.65에서 DiT 이득이 없으면 τ_vae 0.45 행을 빼는 식이다.

**이미지:** combo_grid와 같은 3장을 같은 순서로 쓴다 — `img00000028 img00000009 img00000047`.
- run_pool 시드(7730 + 1000k + rnd, k = 목록 위치)가 combo_grid와 같다.
- img00000009(k = 1)는 B_k4m25와 tau_deep_256에서도 위치가 1이라 시드가 같다. 그래서 0.65/0.65, 0.50/0.65, 0.65/0.35 세 칸에서 재현성(장치 간 포함)을 대조할 수 있다.
- 0.65/0.65도 새로 돌려 25칸이 같은 시드 체계를 쓰게 한다.

**평가 모델:** DiT klein9b(combo_grid 연속성)와 qwen2511(VAE 화이트박스), GAN 3, Diff 3.
판단은 계열별로 따로 한다. DiT는 VAE 항, GAN·Diff는 ID 항이 온패스라서 최적 τ가 계열마다 다를 수 있다.

## 0단계 판정 규칙 (미리 정함)

1. **가시성:** 사용자 육안(전체·확대 그리드)이 1순위이고, >8/255 채널 비율 1%를 보조 지표로 쓴다.
2. **방어:** 칸마다 계열별 평균 CIDR(IR-SE50)을 낸다(DiT, GAN, Diff 따로). 2·3군도 함께 싣는다.
3. **후보 조건:** 안 보이는 칸이면서, 어느 계열의 평균 CIDR이 0.65/0.65보다 **0.03 이상** 높고, 3장 중 **2장 이상**에서 같은 방향인 칸. 계열마다 최대 2칸까지 고른다.
4. **확인:** 후보가 있으면 0단계 b에서 20장(confirm20 목록)으로 B_k4m25와 짝지어 비교한다(ΔISM 95% CI). 후보가 없으면 0.65/0.65를 유지한다.
5. **계열마다 결과가 다르면:** 그대로 보고하고, τ를 하나로 갈지 계열별로 갈지는 사용자가 정한다.

## 결정 사항

| # | 내용 | 이 계획의 기본값 | 상태 |
|---|---|---|---|
| D1 | 1단계 보호본 | τ 유지 시 B_k4m25 20장(인자 15개 일치 확인됨), τ가 바뀌면 0단계 b 산출 20장 | 반영 |
| D2 | 본실험 세트 | `csv/clean_celeba.csv` 200쌍(A1/A2 비교군과 같은 짝). τ 튜닝 50장이 들어 있으므로 홀드아웃 `val/ids_test150.txt` 부분집합을 함께 보고 | 반영 |
| D3 | 본실험 20장 재사용 | `ids_main` 앞 20줄을 confirm20 순서로 두면 목록 실행의 시드와 run_pool 시드가 같다 | 반영 |
| D4 | GPU 배정 | 빈 메모리에 끼워 실행 / 빌 때까지 대기 | **대기** |
| D5 | 3군 정의 | cos(clean 합성, 보호본 합성) | **확인 요청** |
| D6 | 해상도 | 256만 | 반영 |
| D7 | 0단계 격자 | 비대칭 25칸 권장 / 대칭 0.05 간격 대안 | **확인 요청** |

## Global Constraints

- 공격 설정(τ 외 고정): `eps 8.0`(초기화 반경, 예산 아님) · `eot_k 4` · `eot_min 0.25` · `steps 800` · `bsearch 10` · `c_init 1000` · `lr 0.003` · `seed 7730` · `es_patience 8` · `es_tol 0.005` · `log_steps 0` · `r50_only` · `w_vae 1.0` · `w_id 1.0` · 입력 `src256/celeba`(256). τ는 0단계 칸 값, 1·2단계는 확정값(기본 0.65/0.65).
- 짝: `csv/clean_celeba.csv`(md5 `013522de700556c6d789cb2e7e884832`, CRLF)의 역순 짝만 쓴다. 정렬 zip 금지. 셸에서 읽을 때는 `tr -d '\r'`.
- 원본 러너와 방어 코드는 수정하지 않는다. 복사본은 실험 폴더 아래에 둔다.
- 모든 python 실행에 `PYTHONNOUSERSITE=1`. 환경에 버전 미고정 설치 금지(pytest도 설치하지 않는다 — 테스트는 assert 스크립트로).
- 결과 파일 덮어쓰기 금지. 채점기는 출력이 있으면 거부한다.
- GPU는 `nvidia-smi --query-compute-apps`로 확인 후 쓴다. 남의 작업 메모리를 침범하지 않는다. D4 결정 전에는 GPU 작업을 띄우지 않는다.
- **run_pool 함정:** 로컬 워커에는 GPU 게이트가 없다(config `gpus`에서 바로 돈다). preflight E2는 스왑 작업 옆에서도 통과한다. 원격 게이트는 명령줄에 `exp256_assist`가 있는 프로세스를 전부 '우리 것'으로 센다. 그래서 띄우기 직전에 직접 확인하고 `gpus`를 D4대로 맞춘다.
- 2단계(본실험)는 1단계 보고 후 **사용자 승인 없이 띄우지 않는다.** 0단계와 1단계는 파일럿이다.
- `pgrep`/`pkill` 패턴은 대괄호로 가린다. 원격 런치는 `ssh -n host "... </dev/null >log 2>&1 & exit 0"`. 실행 중인 bash 스크립트는 제자리에서 고치지 않는다.
- 헤드라인은 1군 IR-SE50과 3군 VGG-Face로 낸다. ArcFace 열은 교차검증으로만 쓴다. 공격 r50, InstantID antelopev2, DiffSwap glint360k r100이 모두 insightface 계열이다.
- 채점은 `CUDA_VISIBLE_DEVICES=""`로 CPU에서 돌린다. 모든 명령은 `cd /data2/deepfake/exp256`에서 실행한다고 가정한다.

## Review Focus

1. **DiffSwap·DiffFace의 구성 의존성.** DiffSwap은 배치 16 안에서 이웃 **타깃** 잠재를 roll로 쓰고, DiffFace는 실행을 시작할 때 seed 404를 한 번 건다. 구성이 다르면 clean과의 비교가 조용히 깨진다.
   → 0단계: 모든 조건(clean 포함)을 같은 3쌍 CSV로 돌리고, DiffFace는 clean을 두 번 돌려 동일성을 확인한다(Task B3).
   → 1·2단계: A2와 같은 구성으로 돌리고, 비보호 위치가 A2 clean과 같은지 확인한다(Task C2).
2. **짝 오류.** → 짝 CSV가 정본과 바이트 동일한지 확인(Task B1, C1)하고, 결정성 재실행이 A1/A2 clean과 같은지 본다.
3. **보호본 합성에서 얼굴 검출 실패.** → 표에 칸마다 n을 싣는다. 테스트는 `test_no_face`와 `test_cos_mean_skips_none`(Task A2)이다.
4. **재사용하는 A1/A2 clean과 비교군이 온전하지 않음.** A1 InstantID clean은 느린 러너 34장과 빠른 러너 166장이 섞여 있다(차이 ≤2/255). A2 DiffSwap `init`은 A2 드라이버 스스로 "200 미만 — 이웃 정합 깨짐" 경고를 남겼다.
   → 3쌍 재실행으로 대조하고(Task C2), 비교군 칸은 장수를 확인한 뒤 미달이면 `미완`으로 적는다(Task A1).
5. **출력 해상도가 모델마다 다름.** DiffSwap은 512, 나머지는 256이다. → 2군은 같은 모델 안에서만 비교한다. 테스트는 `test_pix_resize`(Task A2)다.

---

## 파일 구조

```
exp256/
  gd_paths.py               paths.json 읽기
  score_gd_cidr.py          1군 + 보호본 화질 + 계열 평균 (comfy env)
  score_gd_swap.py          2·3군 (frscore env)
  make_tau_grid.py          τ 격자 육안 그리드 (make_combo_grid.py 일반화)
  swap_tools/
    swap_one.sh             SimSwap · BlendSwap · InstantID · UniFace (쌍마다 독립)
    swap_dfs.sh             DiffSwap — 주어진 짝 CSV 구성 그대로 한 번에
    swap_dff.sh             DiffFace — 주어진 짝 CSV 하나 = 실행 하나 (seed 404 시작 1회)
    make_merged_src.py      치환 소스 폴더 (심볼릭 링크)
    chk_same.py             두 폴더의 같은 이름 PNG 최대 화소차
    tests/                  golden_cidr.py  golden_swap.py  self_test_chk.py
  runs/tau_lo256/           0단계
    config.json  ids_main.txt  ids_pilot.txt  pairs3.csv  paths.json  swap_cells.sh  report_tau.py
  runs/tau_lo256b/          0단계 b (후보가 있을 때만)
  runs/gd256/               1·2단계 (태그 = 확정 τ, 기본 c065b10)
    config.json  ids_pilot.txt  ids_main.txt  pairs_pilot.csv  paths.json  report_gd.py
  supervise_pool.sh         supervise.sh 복사본 (run_cells → run_pool)
```

---

## A. 공용 도구

### Task A1: 경로 표 + 1군 채점기

**Files:**
- Create: `gd_paths.py`, `score_gd_cidr.py`, `swap_tools/tests/golden_cidr.py`

**Interfaces:**
- Produces `gd_paths.Paths(spec_json: str)`: `.src(pid) -> str`, `.prot(cond, pid) -> str`, `.swap(model, cond, pid) -> str`, `.models -> list[str]`(spec 순서), `.family(model) -> str`(`DiT|GAN|Diffusion`).
  spec 형식은 `{"src": 틀, "prot": {"default": 틀, "<cond>": 틀}, "models": {"<m>": {"family": …, "default": 틀, "<cond>": 틀}}}`이다. 틀에는 `{c}`(조건)와 `{i}`(pid)가 들어가고, 조회 규칙은 `d.get(cond, d["default"])`이다.
- Produces CLI `score_gd_cidr.py <prefix> --paths <json> --ids <file> --conds <c,...> [--models <m,...>] [--ref <c,...>]`
  → `<prefix>.md/.json/_perimage.csv`(열 `model,cond,id,irse_loss,arc_cos`).
  · JSON `res[m][cond]` = `{n, ism_irse, cidr_irse, n_arc, ism_arc, cidr_arc, dism_ci}`, 파일이 덜 차면 `{status: "미완 k/N"}`
  · `res[m]["clean"]`에는 `n_bad_irse`(cos < 0.322)와 `n_bad_arc`(cos < 0.238)도 둔다 — FAR 0.1%, 필터가 아니라 기록
  · `dism_ci` = clean과 `--ref` 대비 짝지은 ΔISM(IR-SE50), 부트스트랩 10,000회, seed 0
  · `fam[cond][family]` = 계열 평균 CIDR — 그 계열 모델이 모두 갖춘 칸만
  · `qual[cond]` = 보호본 화질 `{n, psnr, linf, l2, gt8}`(gt8 = 가시성 정의 그대로)

- [ ] **Step 1: 골든 테스트를 쓴다** (CLI를 subprocess로 호출, 스크래치 접두어, 임시 paths.json으로 A1 simswap 지정)
  - `test_matches_paper_perimage`: `--ids runs/eot_ablate/ids_main.txt --models simswap --conds clean,o800e8` 실행 후 (cond, id)마다 `|irse_loss − 골든| ≤ 1e-4`, `|arc_cos − 골든| ≤ 1e-4`. 골든 = `results/paper_cidr_256_perimage.csv`의 simswap 행(11-10 21:36 산출, 입력 스왑은 20:12/20:17이라 유효)
  - `test_missing_cell`: 없는 조건 → `status == "미완 0/20"`, 예외 없음
  - `test_no_overwrite`: 같은 접두어로 다시 실행 → 반환코드 ≠ 0, 출력에 `덮어쓰기 거부`
- [ ] **Step 2: 실패 확인** — `PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" /home/deepfake/miniforge3/envs/comfy/bin/python swap_tools/tests/golden_cidr.py` → FAIL
- [ ] **Step 3: 구현** — 채점 핵심은 `score_paper_cidr.py`에서 그대로 가져온다(pdbench `EI`, `EI.arcface = IDLoss(CKPT)`, md5 `ccee24aae1d3`, antelopev2 det 320·thresh 0.05·가장 큰 얼굴, 장별 `max(0, 1 − Lc/Lp)`). 다른 점은 경로 표, 인자, 기록 항목뿐이다.
- [ ] **Step 4: 통과 확인** → `3 passed`. CPU와 GPU 잡음만으로 1e-4를 넘으면 그 크기를 기록하고, 허용치를 조용히 늘리지 않는다.

### Task A2: 2·3군 채점기

**Files:**
- Create: `score_gd_swap.py`, `swap_tools/tests/golden_swap.py`

**Interfaces:**
- Consumes: `gd_paths.Paths` (A1)
- Produces (import 가능, 실행부는 `if __name__ == "__main__"` 아래):
  · `pix_metrics(clean_png, prot_png) -> tuple[float, float, bool]` → `(psnr_db, ssim, resized)` — score_all 표 B 그대로(크기가 다르면 보호본을 clean 크기로 PIL 리사이즈, `psnr = 10·log10(1/max(mse, 1e-12))`)
  · `fr_embs(png) -> tuple[np.ndarray | None, np.ndarray | None]` → `(arcface, vggface)` 단위벡터 — score_swapsim 그대로
  · `cos_mean(pairs: list[tuple[np.ndarray | None, np.ndarray | None]]) -> tuple[float, int]` — None이 섞인 쌍은 뺀다
  · CLI `score_gd_swap.py <prefix> --paths <json> --ids <file> --conds <c,...> [--models <m,...>]` → `<prefix>.md/.json/_perimage.csv`(열 `model,cond,id,psnr,ssim,resized,arc_cos,vgg_cos`). 칸마다 `n_pix, n_arc, n_vgg`를 내고 md 표에 n 열을 항상 싣는다. 파일이 덜 차면 `미완 k/N`. 계열 평균도 낸다. 출력이 있으면 거부한다.

- [ ] **Step 1: 골든 테스트를 쓴다**
  - `test_swapsim_matches_c20`: confirm20 20장에서 `cos(fr_embs(swaps/celeba/clean/klein9b/{i}), fr_embs(runs/confirm20/swaps/klein9b/C_V065_I065/{i}))` 평균 → ArcFace `0.8500 ± 0.0005`, VGG `0.9007 ± 0.0005` (`results/swapsim_c20.csv`, 11-03 산출, 입력은 10-31·11-02)
  - `test_pix_identical`: `pix_metrics(p, p) == (120.0, 1.0, False)`, p = `runs/a1_256gan/swaps/simswap/clean/img00000002.png`
  - `test_pix_matches_skimage`: simswap clean ↔ o800e8 `img00000002`의 psnr이 `skimage.metrics.peak_signal_noise_ratio(a, b, data_range=1.0)`와 ±1e-6
  - `test_pix_resize`: diffswap clean(512) ↔ simswap clean(256) → `resized is True`
  - `test_no_face`: 회색 256×256 PNG → `fr_embs == (None, None)`
  - `test_cos_mean_skips_none`: 단위벡터 a에 대해 `cos_mean([(a, a), (None, a), (a, None)]) == (1.0, 1)`
  - 주의: `results/B_swap_disruption_celeba.csv`(10-05)는 골든으로 쓰지 않는다. 11-02 재스왑보다 오래됐고, o800e8 행은 짝 버그 시기의 값이다.
- [ ] **Step 2: 실패 확인** — `PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" /data2/cache/pipeline/envs/frscore/bin/python swap_tools/tests/golden_swap.py` → FAIL
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** → `6 passed`

### Task A3: 범용 스왑 드라이버

**Files:**
- Create: `swap_tools/swap_one.sh`, `swap_dfs.sh`, `swap_dff.sh`, `make_merged_src.py`, `chk_same.py`, `tests/self_test_chk.py`

**Interfaces:**
- `swap_one.sh <model> <pairs_csv> <src_dir|-> <out_dir> <gpu>` — model은 `simswap|blendswap|instantid|uniface`이고, `-`는 clean(소스 덮어쓰기 없음)이다. `DRY=1`이면 명령만 출력한다.
  모델별 호출은 A1/A2 드라이버와 똑같이 한다:
  · simswap: `cd swap_runners; $(pyenv simswap) swap_simswap_pair.py`
  · blendswap: 준비 `$(pyenv instantid) runs/a1_256gan/prep_blendswap_pairs_det.py`(STAGE = `<out_dir>/../.stage_<basename>`) 다음 `$(pyenv blendface) swap_blendswap_pair.py`
  · instantid: `cd Instant/InstantID-faceswap; IID_SEED=0 /data2/cache/pipeline/envs/instantid_official/bin/python runs/a1_256gan/swap_instantid_pair_seed_fast.py`(쌍마다 같은 시드 생성기)
  · uniface: `cd swap_runners; ~/miniforge3/envs/facefusion/bin/python swap_uniface_pair.py`(ORT CPU)
  변수는 `env NAME=val cmd`로만 넘기고, 로그는 `<out_dir>.log`에 남긴다.
- `swap_dfs.sh <pairs_csv> <src_dir> <out_dir> <gpu> <work_dir>` — `runs/a2_256diff/driver_diffswap_cond.sh`의 논리 복사(전용 work_dir, `dfs_seed/faceswap_portrait.py` 복사본, `DIFFSWAP_PAIRED=1 DIFFSWAP_SEED=0`). 구성 = 짝 CSV의 쌍 전부를 CSV 순서대로 한 실행에. 로그에 `[paired] 1:1 페어 N쌍`이 있고 N이 CSV 행 수와 같아야 한다.
- `swap_dff.sh <pairs_csv> <src_dir> <out_dir> <gpu> <tag>` — `swap_runners/swap_dfface_pair.sh`를 한 번 부른다. tag는 `/tmp/dfio_pair_<tag>`가 A2(`out_<cond>_k<k>`)와 겹치지 않게 `lo_…`나 `gd_…`로 시작한다.
- `make_merged_src.py <ids_protected> <prot_dir> <out_dir>` — 정본 200 pid마다 심볼릭 링크를 만든다(보호 대상이면 prot_dir, 아니면 `src256/celeba`). `보호 k / 원본 200−k`를 출력한다.
- `chk_same.py <dirA> <dirB> <max_abs_255> [--ids <file>]` — 파일별 최대 |Δ|를 출력한다. 모두 임계 이하이면 `SAME n/n`과 종료코드 0, 아니면 1.

- [ ] **Step 1: `self_test_chk.py`를 쓴다** — 같은 폴더 두 개 → 0, 한 화소를 3 바꾼 폴더를 임계 2로 비교 → 1
- [ ] **Step 2: 실패 확인 → 구현 → self_test PASS**
- [ ] **Step 3: 명령 확인** — 6모델 모두 `DRY=1`로 실행해 env·cwd·python이 A1/A2 드라이버와 같은지 대조한다. `make_merged_src.py`를 `"$(mktemp -d)"`에 실행하면 링크 200개가 모두 실제 파일을 가리켜야 한다.

### Task A4: τ 격자 육안 그리드

**Files:**
- Create: `make_tau_grid.py` (`make_combo_grid.py`를 복사해 일반화)

**Interfaces:**
- `make_tau_grid.py <run_dir> --rows 0.65,0.60,… --cols 0.65,0.55,… --mode full|zoom|diff --out <png> [--cidr <score_gd_cidr json>] [--tag_fmt "V{v}_I{i}"]`
  레이아웃은 combo_grid와 같다(이미지마다 한 블록, 행 τ_vae, 열 τ_id, 확대 96 px × 3, 차분 × 10).
  칸 글자 3줄은 `L2 / L∞`, `|d| / >8%`, `CIDR DiT·GAN·Diff (IR-SE50)`이다. 첫 열 '기준'은 원본이다. 칸 태그는 `V065_I065` 형식.

- [ ] **Step 1: 재현 테스트** — `--rows 0.85,0.80,0.75,0.70,0.65 --cols 같은 값 --mode full --tag_fmt "C_V{v}_I{i}"`로 `runs/combo_grid`를 그려 칸 숫자 `L2`, `>8%`가 사용자가 받은 combo_grid 그림과 같은지 본다. 예: img00000047의 0.85/0.85 칸은 `L2=0.94 Linf=10 |d|=0.20 >8:0.00%`. (`--tag_fmt` 기본값은 `V{v}_I{i}`, v·i는 τ×100 세 자리)
- [ ] **Step 2: 구현 → 통과**

---

## B. 0단계 — τ 경계 파일럿 (`runs/tau_lo256`)

### Task B1: config · 목록 · preflight · 1장 연기 시험

**Files:**
- Create: `runs/tau_lo256/config.json`, `ids_main.txt`(= combo_grid 순서 3줄), `ids_pilot.txt`(`img00000009`), `pairs3.csv`(정본 3행 바이트 그대로), `paths.json`
- Create: `exp256/supervise_pool.sh` — `supervise.sh` 복사본에서 `run_cells.py`를 `run_pool.py`로 바꾼다(0단계 B2, 2단계 D1이 같이 쓴다)

config 핵심:
- `cells`: 25칸 `V{τv}_I{τi}`. 첫 칸은 `V065_I065`(run_pool 원격 동등성 검증이 `cells[0]`의 파일럿 출력을 기준으로 쓴다)
- `common`: Global Constraints의 공격 설정
- `pilot`: `{"cells": ["V065_I065", "V045_I025"], "ids_file": "ids_pilot.txt"}` — 가장 얕은 칸과 가장 깊은 칸이다
- `reference`: `runs/eot_ablate/config.json`. must_match 12개 = eps, eot_min, steps, bsearch, c_init, lr, seed, es_patience, es_tol, r50_only, w_vae, w_id(τ는 설계상 다름, eot_k는 칸에 있어 따로 확인)
- `pairs_csv`: `pairs3.csv` / `final_eval`: false(3장 모두 τ 튜닝 풀, 평가셋과 겹치지 않음)
- `remote`: main_c065와 같게 두고 `root`만 `/home/deepfake/exp256_assist/tau_lo256`
- `swap_models`: `["klein9b", "qwen2511"]` (run_cidr_cells용. GAN·Diff는 `swap_cells.sh`)

`manual` 근거:
- **A3**: 모든 칸에서 w = 1/1이고 τ만 바뀐다. τ_id ≥ 0.25로 양수이며, s1의 음수 체제가 아니다.
- **A4**: tau_deep_256이 bsearch 10에서 0.20/0.20까지 viol 0으로 도달했다. 파일럿이 가장 깊은 칸을 확인한다.
- **B3**: combo_grid와 같은 3장·같은 순서라 사용자 그리드와 나란히 놓을 수 있다. 통계적 결론은 20장 확인(B5)에서 낸다.
- **C1**: 칸 사이에는 τ만 다르다(같은 이미지·시드·clean).
- **C2**: viol>0은 버리지 않고 보고한다.
- **C3**: 답하는 질문은 "0.65 아래에서 가시성 경계는 어디이고, 계열별 CIDR이 그 안에서 계속 오르는가"다. 답하지 않는 것은 1024와 예산 정합 비교다.
- **D1**: 1군은 IR-SE50, 3군은 VGG-Face가 주 지표이고 ArcFace는 교차검증이다.
- **F1**: 3장이라 방향만 본다. 256 한정이다.
- **F2**: bsearch 10(사용자 결정)이다. 이 3장의 0.65/0.65에서는 bsearch 40과 10의 섭동량이 같다.

`paths.json`:
- `prot.default` = `runs/tau_lo256/out/main/{c}/{i}.png`
- `models.<m>.default` = `runs/tau_lo256/swaps/<m>/{c}/{i}.png`
- `clean` 항목은 모델마다 다르다. simswap·blendswap·instantid는 `runs/a1_256gan/swaps/<m>/clean`, uniface는 `runs/a2_256diff/swaps/uniface/clean`, klein9b·qwen2511은 run_cidr_cells가 함께 만드는 clean을 가리킨다. diffswap·diffface는 B3에서 같은 3쌍 구성으로 직접 만든 clean을 가리킨다(A2 clean은 구성이 달라 쓰지 않는다).

- [ ] **Step 1: 확인 스크립트** `runs/tau_lo256/check_b1.py` — ids 순서 == combo_grid, pairs3 3행이 정본과 바이트 동일, 25칸 τ 값이 D7 격자와 일치, `common` == eot_ablate `common`(τ 제외) → 먼저 FAIL, 파일을 만든 뒤 `ALL PASS`
- [ ] **Step 2: preflight** — `/data2/cache/pipeline/envs/frscore/bin/python preflight.py runs/tau_lo256/config.json pilot` → A1(12개)·A2·A3·A5·B1(3쌍)·B2·B3·D2·E1·수동 항목 PASS. E2는 D4로 판단한다.
- [ ] **Step 3: (GPU, D4) 연기 시험** — `run_cells.py runs/tau_lo256/config.json pilot` → 2회(약 35분). viol=0, json `args` 15개 == config, Traceback 없음, 장당 시간을 기록한다. `V065_I065/img00000009`는 시드가 달라(목록 위치 0) B_k4m25와 L2·s 값만 대략 비교한다.

### Task B2: 공격 75회

**Files:**
- Modify: `runs/tau_lo256/config.json`의 `gpus` (D4)

- [ ] **Step 1: 띄우기 직전 확인** — 로컬은 `nvidia-smi --query-compute-apps`에 남의 프로세스가 없는 GPU만 `gpus`에 넣는다. Blackwell은 `ps`로 `exp256_assist` 아래 다른 실험이 도는지 따로 본다.
- [ ] **Step 2: dry run** — `run_pool.py runs/tau_lo256/config.json main --dry` → 작업 75개, k = 0~2, `--seed 7730+1000k`
- [ ] **Step 3: 실행** — `setsid nohup bash supervise_pool.sh runs/tau_lo256/config.json main </dev/null >/dev/null 2>&1 &`. 첫 장이 반입되면 json args·viol을 확인한다.
- [ ] **Step 4: 완료 확인** — `out/main/DONE`, 75/75, 전부 viol=0. 재현성: `V065_I065`·`V050_I065`·`V065_I035`의 img00000009를 B_k4m25·tau_deep_256과 대조(L2 상대차 ≤5%, run_pool l2_tol과 같은 기준)

시간: 75회 × 16.5분 = A6000 20.6시간. 세 장치를 쓰면 약 6~7시간.

### Task B3: 스왑 (8모델 × 25칸 × 3쌍)

**Files:**
- Create: `runs/tau_lo256/swap_cells.sh <model> <gpu>`

**Interfaces:**
- Consumes: A3 드라이버, B1 `pairs3.csv`
- 쌍마다 독립인 4모델: 칸마다 `swap_one.sh <m> pairs3.csv out/main/<cell> swaps/<m>/<cell> <gpu>`. clean은 A1/A2를 쓰고, `chk` 3쌍 재실행으로 대조한다.
- diffswap: clean과 25칸 각각 `swap_dfs.sh pairs3.csv <src> swaps/diffswap/<cond> <gpu> work_dfs/<cond>`(구성 = 같은 3쌍)
- diffface: clean과 25칸 각각 `swap_dff.sh pairs3.csv <src> swaps/diffface/<cond> <gpu> lo_<cond>`. clean은 한 번 더 `lo_clean2`로 돌려 동일성을 확인한다.
- DiT: `run_cidr_cells.py runs/tau_lo256/config.json main klein9b`와 `… qwen2511`(Blackwell, clean 포함)

- [ ] **Step 1: 결정성** — 4모델 `chk_same` ≤1/255(InstantID ≤2/255) `SAME 3/3`. DiffFace `clean` ↔ `clean2` ≤2/255. 넘으면 칸 비교의 근거가 깨지므로 수치를 보고하고 멈춘다.
- [ ] **Step 2: 전 칸 스왑** → 모델마다 25칸 × 3장(+ clean) 완비, 로그에 `Traceback|Error:` 없음, DiffSwap 로그마다 `1:1 페어 3쌍`

시간: 로컬 약 4시간(DiffFace 27회 × 약 7분이 대부분, 37 GB). Blackwell 약 2.5~3시간(qwen2511 78장 × 68초 + 칸마다 모델 적재, klein9b 약 40분).

### Task B4: 채점 · 그리드 · 보고 → 사용자 육안 판정

**Files:**
- Create: `runs/tau_lo256/report_tau.py`

**Interfaces:**
- `report_tau.py <cidr_prefix> <swap_prefix> <out_md>` → 칸 × (가시성 5지표 + 계열별 1·2·3군) 표를 만들고 판정 규칙 2·3을 자동 적용해 후보를 표시한다(가시성은 사용자 판정 칸을 비워 둔다). 출력이 있으면 거부한다.

- [ ] **Step 1: 채점** — `score_gd_cidr.py results/tau_lo256_cidr --paths runs/tau_lo256/paths.json --ids runs/tau_lo256/ids_main.txt --conds clean,<25칸> --ref V065_I065`와 `score_gd_swap.py results/tau_lo256_swap …`
- [ ] **Step 2: 그리드** — `make_tau_grid.py runs/tau_lo256 --rows 0.65,0.60,0.55,0.50,0.45 --cols 0.65,0.55,0.45,0.35,0.25 --mode full|zoom|diff --cidr results/tau_lo256_cidr.json` → 그림 3장(이미지 3장이 각 그림 안에 블록으로)
- [ ] **Step 3: 보고서** → `results/tau_lo256.md`. 메일로 그리드를 첨부해 보내고, **사용자 육안 판정을 받는다.**
- [ ] **Step 4: τ 결정 기록** — 판정 규칙 1~5에 따라 후보가 없으면 0.65/0.65 유지(B5 생략), 후보가 있으면 B5로 간다.

### Task B5 (조건부): 후보 τ 20장 확인 (`runs/tau_lo256b`)

- [ ] **Step 1:** config — confirm20 20장, 같은 순서(B_k4m25와 시드 정합), 후보 칸 1~2개, 나머지는 B1과 같다. preflight → run_pool(20장 × 후보 수 × 16.5분)
- [ ] **Step 2:** 스왑 — DiT 2는 run_cidr_cells(eot_ablate의 qwen2511·klein9b B_k4m25 스왑과 같은 러너). GAN·Diff 6은 Task C2와 같은 방식(DiffSwap 200쌍 치환, DiffFace k0·k1 조각)으로 돌려 1단계 자산으로도 쓴다.
- [ ] **Step 3:** 채점 — B_k4m25 대비 짝지은 ΔISM CI(계열별). 사용자에게 보고하고 τ를 확정한다.

---

## C. 1단계 — 0.65/0.65 기준선 20장 × GAN·Diff 6 (`runs/gd256`)

0단계와 결과에 상관없이 필요하므로 0단계와 **함께** 돌린다. GPU 약 2.3시간이다.

### Task C1: config · 목록 · preflight

**Files:**
- Create: `runs/gd256/config.json`(태그 `c065b10`, 설정은 Global Constraints + τ 0.65/0.65), `ids_pilot.txt`(= `runs/eot_ablate/ids_main.txt` 바이트 동일), `ids_main.txt`(파일럿 20줄 + 나머지 180줄 csv 순서, D3), `pairs_pilot.csv`(정본 20행 바이트 그대로), `paths.json`(`B_k4m25` → `runs/eot_ablate/out/main/B_k4m25`, 우리 스왑 → `runs/gd256/swaps/<m>/{c}`, 비교군·clean → A1/A2)

- [ ] **Step 1: 확인 스크립트** `runs/gd256/check_c1.py` — 위 바이트 동일성, ids_main 200줄 == 정본 pid 집합, 앞 20줄 == ids_pilot, B_k4m25 json 20개 `viol == 0`·`args.eot_k == 4`·must_match 값 == config. 먼저 FAIL을 보고, 파일을 만든 뒤 `ALL PASS`
- [ ] **Step 2: preflight** `… preflight.py runs/gd256/config.json pilot` → PASS(E2는 D4)

### Task C2: 6모델 스왑 + 결정성

- [ ] **Step 1: 쌍마다 독립인 4모델** — `swap_one.sh <m> runs/gd256/pairs_pilot.csv runs/eot_ablate/out/main/B_k4m25 runs/gd256/swaps/<m>/B_k4m25 <gpu>` → 각 20/20. 결정성: 파일럿 앞 3쌍 clean 재실행 vs A1/A2 clean → ≤1/255(InstantID ≤2/255)
- [ ] **Step 2: DiffSwap** — `make_merged_src.py runs/gd256/ids_pilot.txt runs/eot_ablate/out/main/B_k4m25 <tmp>` 다음 `swap_dfs.sh csv/clean_celeba.csv <tmp> <out200> <gpu> runs/gd256/work_dfs/B_k4m25`(약 27분, 14 GB). 보호 20장은 `swaps/diffswap/B_k4m25`로, 나머지 180장은 `_chk`로 옮긴다. `chk_same _chk runs/a2_256diff/swaps/diffswap/clean 2` → `SAME 180/180`
- [ ] **Step 3: DiffFace** — 파일럿 20장은 A2 조각 k0(12장)과 k1(8장)에 있다. 정본 CSV 행 2~26과 27~51로 조각 CSV를 만들고, 치환 소스로 `swap_dff.sh` 2회를 돌린다(tag `gd_B_k4m25_k0`, `_k1`, 약 100분, 37 GB). 비보호 30장은 A2 diffface clean과 대조해 ≤2/255여야 한다.

### Task C3: 채점 · 그리드 · 보고

- [ ] **Step 1:** `score_gd_cidr.py results/gd256_pilot_cidr --paths runs/gd256/paths.json --ids runs/gd256/ids_pilot.txt --conds clean,dfrap,fs8,fs12,init,anti,cmua,o200e8,o800e8,o800e12,B_k4m25 --ref o800e8,fs8`와 `score_gd_swap.py results/gd256_pilot_swap …`. 장수가 미달한 비교군 칸은 `미완`으로 적는다(A2 DiffFace 진행 중, A2 DiffSwap `init` 경고)
- [ ] **Step 2:** 그리드(소스 | 보호본 | 타깃 | 모델별 clean·보호본 합성, clean ArcFace cos < 0.238이면 "기준선 붕괴 — 육안 제외") + `report_gd.py` → `results/gd256_pilot.md`

파일럿 통과 기준:

| # | 기준 |
|---|---|
| P1 | 보호본 20/20 viol=0 (확인됨) |
| P2 | json 인자 15개 = config (확인됨) |
| P3 | 짝 바이트 동일, DiffSwap `1:1 페어 200쌍` |
| P4 | 결정성(C2의 세 검사) |
| P5 | 로그 정상 |
| P6 | 모델별 초/쌍 → 본실험 시간 추정 |
| (정보) P7 | 모델별 ΔISM_IRSE 95% CI, o800e8·fs8 대비 짝 차이 |

200장 확장 권고 기준(결정은 사용자): 6모델 중 4개 이상에서 ΔISM_IRSE CI가 0보다 크면 확장을 권한다.

- [ ] **Step 3:** 0단계(와 B5) 결론과 함께 보고하고 **2단계 승인을 요청한다.** 여기서 멈춘다.

---

## D. 2단계 — 본실험 200쌍 (승인 후, 확정 τ)

- [ ] **D1 보호본** — 확정 τ가 0.65/0.65면 B_k4m25 20장을, 바뀌면 B5의 20장을 `out/pilot/<tag>/`와 `out/main/<tag>/`에 `cp -p`로 복사하고 `provenance.tsv`에 `reuse` 20줄을 쓴다. D3 덕분에 k = 0~19의 시드가 일치한다. preflight main → `gpus`를 D4대로 맞춘 뒤 `run_pool.py … main --dry`(180개, k = 20~199) → `supervise_pool.sh`로 띄운다 → DONE, 200/200 viol=0, args 일치를 확인한다. 시간: 180 × 16.5분 = A6000 47.7시간(Blackwell은 main_c065 provenance상 약 1.6배 빠르다). 세 장치면 약 13시간.
- [ ] **D2 스왑** — 4모델은 `swap_one.sh <m> csv/clean_celeba.csv <prot200> …`, DiffSwap은 `swap_dfs.sh` 200쌍, DiffFace는 A2와 같은 8조각(잠금으로 GPU 2장 공유). 시간: DiffFace 약 6.7시간(2장이면 약 3.4시간), 나머지는 1시간 이내.
- [ ] **D3 채점·보고** — 200장과 test150 두 세트로 1·2·3군을 내고 `results/gd256_main.md`를 쓴다. 메일을 보내고 메모리·핸드오프를 갱신한다.

---

## 일정 (2026-11-11 12:45 기준)

| 장치 | 지금 | 비는 시점(추정) |
|---|---|---|
| GPU0·GPU1 | A2 DiffFace 작업자 2개(남은 1,075쌍, 조각당 약 2,420초) | 11-12 03시경 |
| Blackwell | tau_deep_256 Qwen 스왑(다른 세션, 12:37 시작) | 오늘 오후 |

| 단계 | GPU 일 | 비고 |
|---|---|---|
| 0단계 공격 | A6000 20.6시간(세 장치 약 6~7시간) | Blackwell이 비면 시작, 로컬은 03시 이후 합류(D4 = 대기일 때) |
| 0단계 스왑 | 로컬 약 4시간 + Blackwell 약 3시간 | 공격과 겹칠 수 있음 |
| 1단계 | 약 2.3시간(DiffFace 100분) | 0단계와 병행 |
| 0단계 b | 후보당 5.5 GPU시간 + 스왑 약 4시간 | 조건부 |
| 2단계 | 공격 약 13시간(세 장치) + 스왑 약 8시간 | 승인 후 |

## 해석 주의 (보고서에 그대로 싣는다)

- 0단계 3장과 1단계 20장은 모두 τ 튜닝 풀이다. τ를 고르는 데 쓰고, 헤드라인은 2단계 200장(+test150)으로 낸다.
- **SimSwap 선례**(200장, IR-SE50): FaceShield ε8이 0.422로 Ours CW-8(유계) 0.211보다 높다. GAN은 우리 방법이 가장 약한 곳이다.
- **무계라 섭동량이 비교군보다 크다**(256 L∞ 평균 약 18, PSNR 약 46). 0단계 깊은 칸은 더 크다. 예산을 맞춘 비교라고 쓰지 않는다.
- DiffSwap은 clean 단계부터 신원 전이가 약해 CIDR 천장이 낮다.
- ArcFace 열의 우위는 같은 계열 인코더에서 생긴 누수일 수 있다.
- **"0.65는 격자 모서리이니 더 내리면 계속 오른다"는 예측은 11-03에 한 번 틀렸다**(tau-turning-point-070). 0단계는 그 예측을 다시 세우는 것이 아니라 재는 것이다. 0.65/0.65가 이기면 그대로 유지한다.
