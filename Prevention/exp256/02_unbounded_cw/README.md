# 02 — 예산 없는 C&W: τ 와 c 의 구조 (2026-10-06 ~ 10-13)

## 질문

L∞ 예산을 없애고 τ 제약(hinge `max(s−τ, 0)`)과 L2 최소화만 남기면 같은 제약을 더 작은 섭동으로 만족하는가?
이때 C&W 의 가중치 c 와 두 τ 는 각각 무엇을 정하는가?

## 설정

- 파일럿 20장: 01 과 같은 소스·타깃이고, 본실험과 신원이 겹치지 않는다.
- 교체 모델: klein9b, qwen2511
- 공격: [`attack_cw_unbounded.py`](../../attack_cw_unbounded.py). 섭동을 tanh 로 재매개화하고, c 는 이진탐색한다.
  `--eps` 는 초기화 난수의 반경일 뿐 예산이 아니다.
- 그 밖에 c 축, 스텝 사다리, τ 행렬을 1장 격자로 탐색했다. 칸 목록은 `cells/tau/`, `cells/one/` 에 있다.

## 결과 ([results/SUMMARY.md](results/SUMMARY.md))

| 조건 | L∞ | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| 예산 있음 ε=8, c=200, 800스텝 (01 본실험 설정) | 8.0 | 37.41 | 0.9454 | 0.0321 |
| 예산 없음, τ 0.71 / −0.12 | 32.3 | 40.96 | 0.9717 | 0.0142 |
| 예산 없음, τ 0.95 / −0.12 | 30.4 | 42.97 | 0.9841 | 0.0067 |
| 예산 없음, τ 0.10 / −0.50 (예전 설정) | 100.9 | 24.02 | 0.7213 | 0.3036 |

- 같은 τ 0.71 / −0.12 에서 예산을 없애면 LPIPS 가 절반 아래로 내려간다. 대신 L∞ 는 30 안팎까지 커진다.
- 항 절제: ArcFace 항을 끄고 VAE 항만 남긴 칸은 CIDR 평균 0.174 (klein9b 0.239, qwen2511 0.109) 였다.

**c 와 τ 의 구조** (10-13, 1장 격자 45런, 시드 3개):

1. **c 는 τ 의 함수다.** 이진탐색은 τ 를 달성하는 최소 c 를 찾는다. 그래서 τ 를 조이면 수렴 c 가 14.8 → 73.0 으로 따라 움직였다.
   사람이 고르는 손잡이는 c 가 아니라 τ 다.
2. **깨끗한 원본은 손실의 임계점이다.** u=v 에서 코사인의 기울기는 0 이고, 왜곡 항의 기울기도 0 이다.
   그래서 원점을 벗어나려면 c 가 일정 값을 넘어야 한다. 초기화 난수는 원점에서 밀어내는 역할을 한다.
   이 임계 c 는 스텝 수에 따라 다르다(200스텝 ≈16, 800스텝 ≈5.5).
3. **경계를 넘는 c 는 낭비다.** hinge 가 τ 에서 기울기를 끊기 때문에 c 를 6 → 32 로 키워도 s_id 는 그대로였고 PSNR 만 48.9 → 47.5 로 떨어졌다.
4. **제약은 두 개인데 c 는 하나다.** c 가 두 hinge 에 똑같이 곱해지므로 더 빡빡한 제약이 c 를 정한다.
   한 축만 돌려서는 이 관계가 안 보여 2차원 τ 격자가 필요하다는 결론이 났다.

![예산 있음 vs 없음](results/grid_bounded_vs_unbounded.png)

열 순서: 원본 | 예산 있음 c=200 (L∞=8) | 차분×10 | 예산 있음 c=50 | 차분×10 | 예산 없음 (L∞≈30) | 차분×10

## 결론과 다음 단계

- 예산 없는 형태가 같은 제약을 더 낮은 LPIPS 로 만족한다. 대신 L∞ 가 30 안팎으로 커진다.
- 실험에서 조정할 것은 τ 두 개뿐이다. 다음 단계([../03_tau_map/](../03_tau_map/))에서 τ 2차원 지도를 그리고 학습률을 정했다.

## 파일

| 경로 | 내용 |
|---|---|
| `scripts/run_unbounded.sh`, `run_ub_*.sh`, `run_ub*_cidr.sh` | 예산 없는 C&W 실행과 CIDR 채점 |
| `scripts/run_c*.sh`, `run_cgrid*.sh`, `run_csearch.sh`, `score_cgrid.py` | c 축과 c 격자 |
| `scripts/run_tau*.sh`, `run_taugrid.sh`, `make_tau_matrix.py` | τ 축과 τ 행렬 |
| `scripts/run_ablate_terms.sh`, `run_vaeoff.sh`, `run_texmask.sh` | 항 절제, VAE 항 끄기, 질감 가중 마스크 |
| `scripts/make_*grid*.py`, `build_grids*.sh` | 비교 그리드 |
| `results/SUMMARY.md` | 전 조건 요약 |
| `results/HANDOFF_FOR_WRITING.md` | 이 시점의 연구 정리 (논문 서론·관련연구 작성용 인수인계 문서) |

## 실행

```bash
cd /data2/deepfake/exp256
bash run_unbounded.sh          # 예산 있음과 같은 τ 로 직접 비교 (c 이진탐색 5라운드 × 200스텝)
```

각 `run_*.sh` 머리말에 칸 설정과 출력 위치(`/data2/deepfake/exp256/tau/<칸>/`)가 적혀 있다.
공격 환경은 `~/miniforge3/envs/instantid` 이고, 스크립트는 `/data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_unbounded.py` 를 부른다.
