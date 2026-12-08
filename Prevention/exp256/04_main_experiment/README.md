# 04 — 비가시 구간 찾기와 τ 확정 (2026-10-24 ~ 11-04)

## 질문

1. 각 항 단독으로는 τ 를 어디까지 내려야 노이즈가 눈에 보이는가?
2. 두 τ 의 조합 가운데 눈에 안 보이면서 방어가 가장 센 칸은 어디인가?
3. 그 칸이 20장, 그리고 200장에서 비교군을 이기는가?

## 런 (모두 [`attack_cw_unbounded.py`](../../attack_cw_unbounded.py), lr 0.003, EOT k=4)

| 런 | 날짜 | 내용 |
|---|---|---|
| `term_isolation` | 10-25 | 두 항을 하나씩만 켜고 가시성 경계 찾기 |
| `boundary_fine` | 10-27 | 각 항의 경계를 0.95~0.75 에서 0.05 간격으로 좁히기 |
| `texmask` | 10-27 | 평탄한 면의 섭동에 벌점을 더 주는 질감 마스크 |
| `combo_grid` | 10-28 | τ_vae × τ_id ∈ {0.85 … 0.65}², 5×5 = 25칸 × 3장 |
| `confirm20` | 10-31 | 4칸 × 20장 확인: 0.85/0.75, 0.75/0.70, 0.70/0.65, 0.65/0.65 |
| `main_c065` | 11-02 | τ 0.65/0.65 본실험, 평가셋 200쌍 |
| `jitter_pilot`, `tau_id_deep` | 11-03 | EOT 정렬 지터, τ_id 를 음수까지 내리기 |
| `extra_base` | — | 평가셋 보충 쌍에 비교군 5종 보호본 생성 (`runs/build_extra_baselines.sh`) |

## 결과

**조합 격자** (3장): 25칸 모두 제약을 만족했다(viol=0). s_vae 와 s_id 는 각자 τ 에 정확히 내려앉았다. 실제 손잡이는 τ 뿐이고 c 와 가중치는 영향이 없다는 뜻이다.
L∞ 는 칸마다 최대 13~18 이라 ε=8 에 맞는 칸은 없었다. 육안 판정(사용자)으로는 **0.65/0.65 까지 노이즈가 보이지 않았다.**

**confirm20** (20장, klein9b, clean ISM 0.5432):

| 칸 | L2 | PSNR | L∞ 중앙 | CIDR ArcFace | CIDR IR-SE50 |
|---|---|---|---|---|---|
| 0.85/0.75 | 1.18 | 51.4 | 14 | 0.140 | 0.134 |
| 0.75/0.70 | 1.66 | 48.5 | 15 | 0.195 | 0.175 |
| 0.70/0.65 | 1.95 | 47.1 | 16 | 0.230 | 0.212 |
| 0.65/0.65 | 2.23 | 46.0 | 17 | 0.262 | 0.222 |
| FaceShield ε8 | | 37.2 | | 0.204 | 0.232 |
| FaceShield ε12 | | 36.6 | | 0.234 | 0.279 |
| Initiative | | 34.4 | | 0.279 | 0.303 |

- 0.65/0.65 와 0.70/0.65 의 짝지은 ISM 차이는 유의하지 않았다.
- IR-SE50 기준으로는 0.65/0.65 가 FaceShield 보다 낮다. 우리 쪽 우위는 PSNR(약 +10 dB) 이다.
- FAR 0.1% 기준 보호 성공률은 ArcFace 20%, IR-SE50 10% 다. 보호본 합성 대부분이 여전히 원래 인물로 인식된다.

**τ 0.70 아래에서 수익이 멈춤** (11-03, confirm20 × DiT, ArcFace·VGG-Face): 0.70/0.65 → 0.65/0.65 에서 섭동은 1.2 dB 더 들어갔다.
그런데 원본 합성 ↔ 보호본 합성 코사인은 오히려 올라갔고, qwen2511 CIDR 은 0.209 → 0.203 으로 내려갔다.

**τ_id 는 외부 인식기를 움직이지 못함**: 보호된 소스 이미지 자체를 갤러리 3,000장에서 식별하게 했다.
우리 네 칸은 모두 clean 과 같았다(ArcFace Acc@1 1.000, VGG-Face Acc@1 0.850). FaceShield ε12 는 VGG-Face Acc@1 을 0.900 → 0.450 으로 떨어뜨렸다.
신원 항이 공격 쪽 정렬 격자에만 맞춰지고, 평가자가 얼굴을 다시 검출·정렬하면 효과가 사라지는 것으로 본다.
([results/srceval_ladder.md](results/srceval_ladder.md), [results/ident_c20.md](results/ident_c20.md))

**평가셋과 임계값**:
- 평가셋은 τ 선정에 쓴 50쌍을 빼고 다시 정했다. 홀드아웃 148쌍에 보충 52쌍을 더해 200쌍이다(`common/data/val/`).
- 얼굴 인식 임계값을 직접 교정했다. ArcFace FAR 0.1% = 0.238, IR-SE50 FAR 0.1% = 0.322 이다(`common/scripts/calc_fr_threshold.py`).

**main_c065**: 0.65/0.65 본실험이다. 서버 기록상 11-03 까지 200장 중 141장을 만들었다.
이 런과 confirm20 은 c 이진탐색을 최대 40 라운드 돌렸다. 11-05 부터 새 실험은 상한을 10 으로 내렸으므로, 두 묶음의 L2·L∞ 를 나란히 비교하지 않는다.

## 결론과 다음 단계

- τ 는 0.65/0.65 에서 멈췄다. 더 내려도 DiT 에서 수익이 없고, τ_id 는 평가 인코더로 전이되지 않는다.
- 병목은 τ 값이 아니라 신원 항의 정렬 강건성과 VAE 항이 실제 추론에서 살아남는지다.
  다음 단계([../05_analysis/](../05_analysis/))에서 EOT, 해상도, 마스크를 하나씩 확인했다.

## 파일

| 경로 | 내용 |
|---|---|
| `runs/<런>/config.json` | 칸 설정, 목적, 질문 (`purpose`, `question` 필드) |
| `runs/<런>/checklist_*.md`, `pilot_report_*.md` | 체크리스트와 파일럿 기록 |
| `runs/chain_*.sh`, `make_*_cfg.py`, `run_swap_c20.sh`, `score_c20_k4b.sh` | 공격 → 스왑 → 채점 체인, config 생성 |
| `scripts/run_cidr_cells.py`, `score_cidr_cells.py` | 원격 DiT 스왑(clean 을 먼저 돌림), 두 인코더 채점 |
| `scripts/score_src_eval.py`, `score_identification.py` | 보호된 소스 자체의 신원 유사도와 식별률 |
| `scripts/score_main.py`, `score_quality.py`, `score_swap*.py`, `score_vs_clean.py`, `score_ism2.py` | 본실험 채점 |
| `scripts/make_*grid*.py`, `make_*table*.py` | 그리드와 논문 형식 표 |
| `results/c20x3_summary.md`, `c20all_paper_tables.md` | confirm20 × DiT 3~4종 요약과 표 |

## 실행

```bash
cd /data2/deepfake/exp256
python preflight.py runs/combo_grid/config.json pilot
python run_cells.py runs/combo_grid/config.json main
bash runs/chain_confirm20.sh                         # 체크리스트 → 파일럿 → 본실험 → 스왑·CIDR 채점 → 메일
/data2/cache/pipeline/envs/frscore/bin/python run_cidr_cells.py runs/<런>/config.json main <모델>
```

원격 DiT 스왑은 Qwen 에 BFS 머리 교체 LoRA 를 붙여 돌렸다(`run_cidr_cells.py` 의 `MODELS` 표).
