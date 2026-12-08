# 01 — L∞ 예산(ε=8/255) 안의 벤치마크 (2026-09-25 ~ 10-05)

## 질문

L∞ ≤ 8/255 예산 안에서 우리 C&W 공격(VAE 잠재 항 + ArcFace 신원 항)으로 만든 보호본이
DiT 얼굴 교체 모델 4종에서 기존 방어 기법보다 신원 전달을 더 잘 막는가?

## 설정

- 데이터: CelebA-HQ 200쌍. 소스와 타깃은 1:1, 256×256 PNG 다(JPEG 재인코딩 없음).
- 교체 모델: Qwen-Image-Edit 2509 / 2511, FLUX.2-klein 4B / 9B. 원격 Blackwell 서버에서 돌렸다.
- 비교군: Initiative, Anti-Forgery, DF-RAP, FaceShield ε8 / ε12 ([../../baselines/](../../baselines/))
- 우리 방법: 예산 안 C&W. 섭동은 δ = (ε/255)·tanh(w) 로 두고, 스크립트는 [`attack_eot_pilot.py`](../../attack_eot_pilot.py) 다.
  EOT k=4 를 쓰고, 신원 항은 ArcFace r50 하나다. 파일럿 20장으로 τ 와 스텝을 다시 골랐다.
  - τ: τ_vae 0.71, τ_id −0.12
  - 스텝: 800 (조건 이름 `o800e8`)

## 결과

**스텝 비교** (파일럿 20장, [results/STEP_TABLE.md](results/STEP_TABLE.md)). 스텝을 늘릴수록 같은 L∞ 에서 화질이 좋아진다.
LPIPS 는 200 스텝 0.0520, 800 스텝 0.0321, 1600 스텝 0.0235 였다.
CIDR 은 200~1600 스텝 사이에서 거의 같았고, 3200 스텝에서 가장 낮았다.
기록에는 800~1600 이 권장 구간으로 남아 있다. 800 은 3.9시간, 1600 은 7.5시간이 걸렸고, 최종 설정은 800 이다.
τ 는 CIDR 이 비슷한 후보 가운데 LPIPS 가 가장 작은 것을 골랐다.

**본실험** (n=200, [results/C_defense_celeba.csv](results/C_defense_celeba.csv), 10월 초 채점 방식):

| 조건 | qwen2509 | qwen2511 | klein4b | klein9b | 3모델 평균 (klein4b 제외) |
|---|---|---|---|---|---|
| Ours 800 (ε=8) | 0.447 | 0.520 | 0.166 | 0.438 | **0.468** |
| FaceShield ε12 | 0.247 | 0.287 | 0.066 | 0.223 | 0.252 |
| FaceShield ε8 | 0.223 | 0.247 | 0.058 | 0.201 | 0.224 |
| Initiative | 0.232 | 0.160 | 0.068 | 0.274 | 0.222 |
| DF-RAP | 0.061 | 0.000 | 0.039 | 0.069 | 0.043 |
| Anti-Forgery | 0.000 | 0.000 | 0.005 | 0.000 | 0.000 |

(값은 CIDR.) klein4b 는 보호하지 않은 원본 합성도 소스 신원을 거의 옮기지 못해 평균에서 뺐다.

보호본 화질 ([results/A_protected_quality_celeba.csv](results/A_protected_quality_celeba.csv)), Ours 800:
LPIPS 0.0317 · PSNR 38.17 · SSIM 0.9539 · FID 28.06.

## 결론과 다음 단계

- 예산 안에서는 DiT 모델에서 비교군을 앞섰다.
- 다만 이 CIDR 은 논문 정의로 바꾸기 전 방식이다. 11-10 에 논문 정의로 다시 채점하면 격차가 줄어든다. 결과는 [../06_bench_matrix_256/](../06_bench_matrix_256/) 에 있다.
- 이 단위의 보호본은 11월 256 행렬 표의 "Ours CW-8 / CW-12" 행이 된다. 이 행은 02 이후의 무예산 C&W 계보가 아니다.
- 다음 단계([../02_unbounded_cw/](../02_unbounded_cw/))에서는 같은 파일럿 20장으로 예산 없이 τ 제약만 두는 원래 C&W 형태(`attack_cw_unbounded.py`)를 비교했다.
- 10-05 에 짝짓기 버그를 찾았다. 드라이버가 설계와 반대로 소스와 타깃을 정순으로 짝지었다. 그 전 산출물은 폐기했고, 위 표는 바로잡은 뒤의 결과다.

## 파일

| 경로 | 내용 |
|---|---|
| `scripts/run_main.sh` | 본실험 전체: 보호본 생성 → DiT 4종 스왑 → 채점 |
| `scripts/run_ours800.sh` | Ours 800 스텝 보호본과 스왑 (`bash run_ours800.sh 8`) |
| `scripts/exp256_prot.sh`, `exp256_ours.sh`, `exp256_swaps.sh`, `fs_redo.sh` | 보호본과 스왑 단계 스크립트, FaceShield 재생성 |
| `scripts/run_tau*.sh`, `score_tau*.py` | 파일럿 τ 탐색 (6단계) |
| `scripts/run_timing.sh`, `score_step.py`, `summarize_step.py`, `final_step_table.py` | 스텝 비교와 시간 측정 |
| `results/A_*` ~ `G_*` | 화질, 교란, 방어, clean 유효성, 시간, 스왑 유사도 (celeba 본실험과 step 파일럿) |
| `cells/pilot/`, `cells/timing/` | 파일럿과 시간 측정 칸의 목록 |

## 실행

```bash
cd /data2/deepfake/exp256
bash run_main.sh celeba                         # 서버 원위치. 진행: bash status.sh
/data2/cache/pipeline/envs/frscore/bin/python score_all.py celeba   # 채점 (common/scripts)
```

공격 환경은 `~/miniforge3/envs/instantid`, 채점 환경은 `/data2/cache/pipeline/envs/frscore` 이다.
DiT 스왑은 원격 서버의 `protect_image` 환경에서 돌렸다.
