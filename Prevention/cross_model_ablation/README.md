# cross_model_ablation — 신원은 어느 채널로 전달되나 (2026-07-03 ~ 07-17)

Qwen-Image-Edit 에서 "얼굴 신원 = VAE 채널"을 확인한 뒤([../qwen_edit_attack/](../qwen_edit_attack/)), 이것이
다른 이미지 편집 모델에도 성립하는지 확인한 채널 절제 실험이다. 계획서: [../ablation_plan.md](../ablation_plan.md).

## 방법

실제 파이프라인을 그대로 돌리되, 소스(head) 이미지를 **한 경로에서만 타깃으로 바꿔** 넣는다(기울기 없음).

- baseline — 모든 경로에 소스
- no_VAE — VAE 경로만 타깃, 의미 경로(VLM/ViT)는 소스
- no_VLM(no_semantic) — 의미 경로만 타깃, VAE 는 소스

출력 얼굴이 어느 쪽을 따라가는지 ISM(antelopev2 코사인)으로 본다. 1쌍, head swap 프롬프트, 네이티브 해상도(~1MP).

## 결과

![모델별 결과 표](results/cross_model_summary.png)

| 모델 | 유형 | baseline ISM(소스) | no_VAE ISM(소스) | no_VAE ISM(타깃) | no_semantic ISM(소스) |
|---|---|---|---|---|---|
| Qwen-Image-Edit 2511 | coupled (Qwen2.5-VL) | 0.57 | 0.17 | 0.65 | 0.61 |
| Qwen-Image-Edit 2509 | coupled (Qwen2.5-VL) | 0.64 | 0.07 | 0.87 | 0.63 |
| Step1X-Edit | coupled (Qwen2.5-VL) | 0.92 | 0.06 | 0.88 | 0.92 |
| BAGEL | coupled (SigLIP ViT) | 0.99 | 0.08 | 0.97 | 0.98 |
| OmniGen2 | decoupled (텍스트만) | 0.34 | 0.08 | 0.25 | — |
| FLUX.1-Kontext | decoupled (텍스트만) | 0.95 | 0.04 | 0.91 | — |

- 6개 모델 모두 **VAE 경로를 타깃으로 바꾸면 얼굴이 타깃으로 넘어간다.** 의미 경로를 바꾸면 옷·스타일만 바뀐다.
- BAGEL 은 Qwen 계열이 아닌 SigLIP ViT 를 쓰는데도 같은 결과 — 특정 VLM 에 국한된 현상이 아니다.
- OmniGen2·FLUX-Kontext 는 이미지가 VAE 로만 들어가서(의미 인코더는 텍스트만 봄) no_semantic 칸이 없다.

![모델별 소스 이미지 경로](results/mechanism_diagram.png)

같은 폴더의 `omnigen2_vae_attack.py` 는 VAE C&W 공격을 OmniGen2 에 옮겨 본 것이다(ISM 0.94 → 0.73).

## 파일

| 파일 | 모델 | 서버 원위치 |
|---|---|---|
| `qwen_edit_attack/eval/channel_ablation.py` | Qwen 2511/2509 (레퍼런스 구현) | `Prevention/qwen_edit_attack/eval/` |
| `from_Step1X-Edit/step1x_ablation.py` | Step1X-Edit | `Prevention/Step1X-Edit/` (원본 저장소 안) |
| `from_BAGEL/bagel_ablation.py` | BAGEL | `Prevention/BAGEL/` (원본 저장소 안) |
| `omnigen2_ablation.py`, `omnigen2_clean.py`, `omnigen2_vae_attack.py` | OmniGen2 | 이 폴더 |
| `flux_ablation.py` | FLUX.1-Kontext | 이 폴더 (`../flux_kontext.py` 는 실행 확인용) |
| `make_mechanism_diagram.py` | 그림 생성 | 이 폴더 |

Step1X-Edit·BAGEL·OmniGen2 원본 저장소와 우리가 고친 부분은 [../baselines/](../baselines/) 에 정리했다.
입력 이미지와 모델별 출력 그림은 실존 인물 사진이라 올리지 않았다. 수치 CSV 는 원래 없고, 위 표가 결과 전부다.

## 서버에서 쓰는 법

- 경로: `/data2/deepfake/DeepFake_Prevention/Prevention/cross_model_ablation`
- 환경: OmniGen2 `~/miniforge3/envs/omnigen2`, BAGEL `/data2/cache/pipeline/envs/bagel`,
  Qwen `/data2/cache/pipeline/envs/protect_image` (계획서에는 `qwen-edit` 환경도 적혀 있으나 지금 서버에는 없다)
