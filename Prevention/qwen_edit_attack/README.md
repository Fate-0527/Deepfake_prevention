# qwen_edit_attack — Qwen-Image-Edit 의 VAE 경로 공격 (2026-07)

범용 편집기 **Qwen-Image-Edit-2511 + BFS head-swap LoRA** 로 하는 얼굴 교체는 ArcFace 를 쓰지 않고
**VAE 잠재로 신원을 읽는다**. 그래서 기존 ArcFace 교란 방어가 통하지 않는다. 이 폴더는 그 사실을 확인하고
얼굴 영역 VAE 잠재를 겨냥한 C&W-L2 보호 섭동을 만든 7월 실험 전체다.

![Qwen-Image-Edit 파이프라인](results/qwen_pipeline_diagram.png)

## 먼저 읽을 문서

| 순서 | 문서 | 내용 |
|---|---|---|
| 1 | [PROJECT_STATUS.md](PROJECT_STATUS.md) | 전체 요약 — 위협 모델, 핵심 결과(τ 0.10: CIDR 0.513, 보호율 77%), ArcFace 공격과의 비교 |
| 2 | [EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md) | 최종 실험 구성(데이터셋·실험 3단·크로스모델) |
| 3 | [EVALUATION_AND_EXPERIMENTS.md](EVALUATION_AND_EXPERIMENTS.md) | 지표 정의와 실험별 결과 |
| 4 | [ATTACKS.md](ATTACKS.md) | 시도한 공격 목적함수 목록 |
| 5 | [celeba_study/results/COMPARISON2_ID_vs_VAE.md](celeba_study/results/COMPARISON2_ID_vs_VAE.md) | ArcFace(ID) 공격 vs VAE 공격, 같은 Qwen·n=199 |
| 6 | [celeba_study/results/TAU_SELECTION_FORPPT.md](celeba_study/results/TAU_SELECTION_FORPPT.md) | τ=0.10 선정 근거 |

참고 문서: `RELATED_WORK_METHODS.md`(선행 연구), `DATASET_SIZE_JUSTIFICATION.md`(표본 수 근거),
`CROSS_MODEL_EVAL_PLAN.md`(FLUX 등 타 모델 평가 계획), `HANDOFF_2026-07-24.md`, `RESUME_AFTER_REBOOT.md`(당시 운영 기록).

## 폴더

| 폴더 | 내용 |
|---|---|
| `attack/` | Qwen 공격 초기 구현 |
| `celeba_study/` | CelebA-HQ·FFHQ 본 실험 — 공격(`attack_celebahq.py` 등), τ·κ·스텝 스윕, 절제, 평가 스크립트, `results/` 표 |
| `eval/` | 채널 절제(`channel_ablation.py`) 등 평가 도구 |
| `probe/` | Tweedie·종단간 역전파 가능성 프로브 |
| `sd15_editing/` | InstructPix2Pix(SD1.5) 편집 실험 — PhotoGuard·PGD 비교 |
| `target_preserve/` | "출력 = 타깃 유지" 표적 공격 시도와 정렬 분석 |
| `pipeline/`, `scripts/` | 실행 보조 |

## 저장소에 없는 것

입력 이미지(`data/`, `sources_*`), 보호본(`protected_*`), 모델(`models/`), 출력 이미지는 올리지 않았다.
PhotoGuard 는 원본 저장소(https://github.com/madrylab/photoguard)를 그대로 썼다.
웹에서 받은 실존 인물 사진이 들어간 비교 그림(`results/cmp_*.png` 등)은 공개 저장소에 올리지 않았다.

## 서버에서 쓰는 법

- 경로: `/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack`
- 환경: 공격·평가 `/data2/cache/pipeline/envs/protect_image/bin/python`,
  InsightFace 평가 `/data2/cache/pipeline/envs/instantid_faceswap/bin/python`
- 원격 GPU 서버(Blackwell)를 쓰는 스크립트의 주소는 `BLACKWELL_HOST`, 비밀번호는 환경변수 `BW_PASS` 로 바꿔 두었다.
  `~/.ssh/config` 에 `Host BLACKWELL_HOST` 별칭을 만들고 `export BW_PASS=...` 후 실행한다.
