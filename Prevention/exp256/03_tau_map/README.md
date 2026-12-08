# 03 — τ 2차원 지도, 학습률, 실험 절차 (2026-10-14 ~ 10-23)

## 질문

1. τ_vae × τ_id 평면에서 섭동 크기(L2, L∞)와 제약 달성은 어떻게 변하는가?
2. 예산 없는 C&W 의 학습률은 얼마가 적당한가?
3. 눈에 보이는 노이즈는 두 항 가운데 어디서 오는가?

## 설정

- 공격: [`attack_cw_unbounded.py`](../../attack_cw_unbounded.py) (EOT k=4, min 0.25, 신원 항 r50 단독)
- **s1 (1단계 τ 지도)**: τ_vae {1.0, 0.9, …, 0.4} × τ_id {−0.05, …, −0.65} 7×7 = 49칸 × 6장.
  GPU 2개에서 약 80시간 걸렸고, 감시자가 죽은 워커를 다시 띄웠다(`scripts/s1_supervisor.sh`, `s1_worker.sh`).
- **lr_low**: lr 6단계(0.0003 ~ 0.1) × τ 3점 × 2장, 1600스텝
- **노이즈 원인 프로브**: 1장(img00000028), 신원 항을 끄고 VAE 항만 켠 칸과 둘 다 켠 칸을 비교 (`scripts/run_probe_vaeonly.sh`)
- **vae_shallow**: 신원 항을 끈 채 τ_vae 0.90~0.99 를 훑는 실험. 파일럿만 통과했고 본실험은 돌리지 않았다.

이 단위부터 **체크리스트 → 파일럿 → 본실험** 절차를 썼다 ([../common/CHECKLIST.md](../common/CHECKLIST.md)).
`runs/<런>/checklist_*.md`, `pilot_report_*.md` 가 그 기록이다.

## 결과

**s1 τ 지도** ([results/s1_map.json](results/s1_map.json)): 칸마다 n, 평균 L2, L∞, 8/255 를 넘는 화소 비율(p8), 제약 위반 수가 들어 있다.
이 격자의 τ_id 범위(−0.05 ~ −0.65)에서는 신원 항이 늘 강하게 켜져 있었다. 그래서 이 격자에서 얻은 τ 영향 비교는 이 범위 안에서만 유효하다.

**학습률** ([runs/lr_low/RESULT.md](runs/lr_low/RESULT.md)), 5라운드 후 최종 L2(2장 평균):

| τ | 0.0003 | 0.001 | **0.003** | 0.01 | 0.03 | 0.1 |
|---|---|---|---|---|---|---|
| 얕음 0.95/−0.15 | 2.967 | 2.771 | **2.728** | 2.842 | 3.292 | 4.474 |
| 중간 0.70/−0.35 | 3.880 | 3.603 | **3.530** | 3.645 | 4.126 | 5.680 |
| 깊음 0.50/−0.60 | 5.290 | 4.905 | **4.827** | 4.916 | 5.284 | 7.188 |

lr 0.003 이 세 τ 모두에서 가장 좋았고, 양쪽 이웃이 더 나빠서 격자 안의 최적점이다. 800스텝에서는 0.001 보다 13~15% 앞선다.

**노이즈 원인** (img00000028): 신원 항을 끄고 VAE 항만 켜면 τ_vae 0.95/0.90/0.80/0.70 에서 L∞ 4/5/7/10 이었다.
8/255 를 넘는 화소는 0% 였다. 같은 τ_vae 0.90 에 신원 항(τ_id 0)을 켜면 L2 가 3.4배, L∞ 가 18 로 커졌다.
**눈에 보이는 노이즈의 주된 원인은 신원 항이다.**

## 결론과 다음 단계

- lr 0.003 이 이후 예산 없는 C&W 실행의 기본값이 됐다.
- 노이즈는 신원 항에서 주로 나온다. 하지만 DiT 교체 모델은 ArcFace 를 쓰지 않으므로 VAE 항을 끄는 선택지는 두지 않았다.
- s1 격자는 τ_id 가 깊은 쪽(−0.05 ~ −0.65)만 덮었다. 다음 단계([../04_main_experiment/](../04_main_experiment/))에서는 두 τ 를 모두 0.85~0.65 로 잡은 5×5 조합 격자를 돌렸다.

## 파일

| 경로 | 내용 |
|---|---|
| `scripts/s1_supervisor.sh`, `s1_worker.sh`, `make_s1_grid.py` | s1 τ 지도 실행과 그리드 |
| `cells/s1/` | s1 칸 목록(`combos.txt`)과 GPU 별 큐 |
| `scripts/run_probe*.sh`, `run_s0_verify.sh`, `run_s05_lr.sh` | 노이즈 원인 프로브, 0단계 검증, 0.5단계 lr |
| `scripts/check_irse_crop.py` | IR-SE50 얼굴 크롭 점검 |
| `runs/lr_low/`, `runs/vae_shallow/` | config, 이미지 목록, 체크리스트, 파일럿 보고서, 결과 |
| `runs/chain_pilots.sh` | 두 런의 파일럿을 이어서 실행 |

## 실행

```bash
cd /data2/deepfake/exp256
python preflight.py runs/lr_low/config.json pilot
python run_cells.py runs/lr_low/config.json pilot
python pilot_report.py runs/lr_low/config.json
python run_cells.py runs/lr_low/config.json main
setsid bash s1_supervisor.sh          # s1 τ 지도 (49칸 × 6장)
```

공격 환경은 `~/miniforge3/envs/instantid` 이고, 실행 틀(`preflight.py`, `run_cells.py`, `pilot_report.py`)은 [../common/](../common/) 에 있다.
