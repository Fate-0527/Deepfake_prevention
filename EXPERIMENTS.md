# Deepfake prevention — 실험 흐름 (2026-06 ~ 11)

얼굴 교체(face swap) 딥페이크를 미리 막는 **선제 방어** 연구의 기록이다.
신원을 넘겨주는 **소스 얼굴 사진**에 눈에 띄지 않는 섭동을 넣는다. 그러면 누군가 그 사진으로 얼굴 교체를 해도 결과물에 원래 신원이 옮겨 가지 않게 하는 것이 목표다.

이 문서는 단계마다 어떤 질문을 했고, 무엇을 했고, 무엇을 알게 됐는지를 시간 순서로 정리한다.
수치는 모두 각 폴더의 원문 문서에서 옮겼다. 다시 실행하는 방법은 [REPRODUCE.md](REPRODUCE.md) 에 있다.

## 용어

| 용어 | 뜻 |
|---|---|
| 소스 / 타깃 | 신원을 주는 얼굴 / 그 얼굴이 들어갈 이미지 |
| 보호본 | 섭동을 넣은 소스 |
| ISM | cos(원래 소스, 합성 결과) — 낮을수록 신원이 덜 옮겨 감 |
| CIDR | 보호 전후 신원 거리의 상대 변화. 클수록 방어 성공. 11월부터는 Baek et al. ICML 2026 정의를 그대로 쓴다. 그 전 수치는 계산 방식이 조금씩 달라 단계끼리 직접 비교하지 않는다 |
| τ_vae, τ_id | C&W 손실의 hinge 목표. VAE 잠재 코사인과 신원 임베딩 코사인을 각각 이 값 아래로 내린다 |

## 한눈에

| 단계 | 기간 | 질문 | 알게 된 것 |
|---|---|---|---|
| ① 첫 보호 실험 | 06 | 얼굴 교체 모델을 돌리고, 신원 임베딩을 교란해 막을 수 있나 | DiffFace·DiffSwap 실행 환경 구축. InstantID 에서 ArcFace 임베딩을 C&W 로 크게 움직일 수 있음 |
| ② Qwen VAE 경로 | 07 | 범용 편집기(Qwen-Image-Edit)로 하는 얼굴 교체도 막을 수 있나 | Qwen 은 신원을 VAE 잠재로 읽는다. ArcFace 공격은 무력하고, VAE 잠재 공격이 통한다 |
| ③ 채널 절제 | 07 | 다른 편집 모델에서도 신원이 VAE 로 들어가나 | 6개 모델 모두 VAE 경로가 얼굴 신원을 정한다 |
| ④ 10종 벤치마크 | 08 | GAN·Diffusion·DiT 10종을 한 번에 막는 손실은 | 신원 항을 인코더 3개 앙상블로 확정(G3b). 평가 인코더 누수를 찾아 제거 |
| ⑤ 논문 실험 | 09 | ε=8/255 예산 안에서 대규모로 재현되나 | 표에 쓰인 "Ours" 가 서로 다른 두 기법이었다는 정합성 문제 발견 |
| ⑥ exp256 | 09-25 ~ 11-18 | 256 해상도 단일 프로토콜에서 τ·구성 요소를 하나씩 확인 | DiT 에서는 앞서지만 10모델 전체에서 FaceShield ε12 를 다 이기는 구성은 아직 없다 |

---

## ① 첫 보호 실험 — DiffFace·DiffSwap 환경, InstantID C&W (2026-06)

**질문.** 공개 얼굴 교체 모델을 실제로 돌릴 수 있는가? 소스의 신원 임베딩을 교란하면 교체를 막을 수 있는가?

**한 일.**
- 프롬프트 없이 얼굴을 교체하는 확산 모델 DiffFace·DiffSwap 을 최신 라이브러리에서 돌아가게 고쳤다.
  DiffSwap 에는 1:1 쌍 모드와 얼굴 검출 보강을 넣었다.
- InstantID 얼굴 교체에서 소스는 ArcFace 임베딩으로만 쓰인다. 그래서 그 임베딩을 미분 가능하게 만들고 C&W 로 교란했다.
  tanh 재매개화, 코사인 마진, c 이진탐색을 썼다.

**결과.** InstantID 스모크 테스트에서는 80스텝, L∞ 7.3/255 로 InsightFace 재검출 기준 cos 가 0.9963 → 0.6093 이 됐다.
이 시기의 DiffFace·DiffSwap 은 실행 환경 구축이 중심이었다. 별도 수치 기록은 남아 있지 않다.

**다음으로.** 07월부터는 ArcFace 를 쓰지 않는 범용 이미지 편집기(Qwen-Image-Edit)로 대상을 옮겼다.
DiffFace·DiffSwap 은 이후 벤치마크(④ ⑥)에서 교체 모델로 계속 쓴다.

**폴더.** [Prevention/Instant/InstantID-faceswap/](Prevention/Instant/InstantID-faceswap/), [Prevention/no_prompt_image_edit/](Prevention/no_prompt_image_edit/)

---

## ② Qwen-Image-Edit 의 VAE 경로 (2026-07)

**질문.** Qwen-Image-Edit-2511 에 머리 교체 LoRA(BFS)를 붙인 얼굴 교체도 기존 방식(ArcFace 임베딩 교란)으로 막을 수 있는가?

**한 일.** 같은 소스 199장, 1024 해상도에서 두 공격을 맞대결시켰다.
- ArcFace 공격: 신원 임베딩을 밀어내는 기존 패러다임, 이미지 전체 L∞ 16/255
- VAE 공격: 얼굴 영역의 VAE 잠재를 겨냥한 C&W-L2, τ_vae 0.10

**결과** ([COMPARISON2_ID_vs_VAE.md](Prevention/qwen_edit_attack/celeba_study/results/COMPARISON2_ID_vs_VAE.md)):

| 지표 | ArcFace 공격 | VAE 공격 (τ 0.10) |
|---|---|---|
| PSNR / SSIM | 29.18 / 0.616 | 32.01 / 0.814 |
| ISM (clean 0.605 →) | 0.544 | 0.197 |
| CIDR | 0.181 | 0.513 |
| 보호율 (ISM < 0.30) | 10.5% | 76.9% |

ArcFace 코사인을 −0.86 까지 밀어도 Qwen 출력의 신원은 거의 그대로였다. Qwen 은 ArcFace 가 아니라 VAE 잠재로 신원을 읽는다.

**다음으로.** 이것이 Qwen 만의 성질인지, 이미지 편집 모델 전반의 성질인지 확인해야 했다.

**폴더.** [Prevention/qwen_edit_attack/](Prevention/qwen_edit_attack/)

---

## ③ 모델 간 채널 절제 (2026-07)

**질문.** 다른 이미지 편집 모델에서도 얼굴 신원은 VAE 경로로 들어가는가?

**한 일.** 파이프라인은 그대로 돌리고, 소스 이미지를 한 경로에서만 타깃으로 바꿔 넣었다(기울기 없음). 출력 얼굴이 누구를 따라가는지 봤다.

**결과** ([cross_model_ablation/README.md](Prevention/cross_model_ablation/README.md)), ISM(소스):

| 모델 | 원래 | VAE 경로만 타깃으로 | 의미 경로만 타깃으로 |
|---|---|---|---|
| Qwen-Image-Edit 2511 | 0.57 | 0.17 | 0.61 |
| Qwen-Image-Edit 2509 | 0.64 | 0.07 | 0.63 |
| Step1X-Edit | 0.92 | 0.06 | 0.92 |
| BAGEL | 0.99 | 0.08 | 0.98 |
| OmniGen2 | 0.34 | 0.08 | — |
| FLUX.1-Kontext | 0.95 | 0.04 | — |

6개 모델 모두 VAE 경로를 바꾸면 얼굴이 타깃으로 넘어갔다. 의미 경로(VLM·ViT)는 옷과 스타일만 바꿨다.

**다음으로.** 얼굴 교체 모델은 신원 인코더를 쓰는 GAN·Diffusion 과 VAE 로 신원을 읽는 DiT 편집기로 나뉜다. 8월에는 이 계열들을 함께 다루는 벤치마크로 넘어갔다.

**폴더.** [Prevention/cross_model_ablation/](Prevention/cross_model_ablation/), 계획서 [Prevention/ablation_plan.md](Prevention/ablation_plan.md)

---

## ④ 교체 모델 10종 벤치마크와 신원 인코더 절제 (2026-08)

**질문.** GAN·Diffusion·DiT 교체 모델 10종을 한 손실로 막으려면 신원 항에 어떤 인코더를 넣어야 하는가?

**한 일.**
- 교체 모델 10종의 1:1 실행기를 만들었다.
  - GAN: SimSwap, inswapper
  - Diffusion: DiffFace, DiffSwap, Face-Adapter, IP-Adapter-FaceID
  - DiT: Qwen 2509 / 2511, FLUX.2-klein 4B / 9B
- 신원 항을 이루는 인코더 조합(G2 ~ G4)을 17장으로 절제했다.

**결과** ([MAIN_EXPERIMENT_PLAN.md](Prevention/MAIN_EXPERIMENT_PLAN.md) 2절), CIDR 평균(7모델):

| 구성 | G2 (2항) | G3a | **G3b (확정)** | G4 (4항) |
|---|---|---|---|---|
| CIDR 평균 | 0.365 | 0.455 | **0.485** | 0.489 |

- 확정한 신원 항은 `max(IR-SE-101, glint360k_r100, w600k_r50)` 이다. 각 인코더가 그 계열을 쓰는 교체 모델을 맡는다.
- 이전 구성은 채점에 쓰는 바로 그 인코더(antelopev2 glintr100)를 공격에 넣고 있었다. 평가 인코더 누수라 폐기했다.

**다음으로.** 손실을 확정했으니 논문 규모 실험으로 넘어갔다.

**폴더.** [Prevention/swap_runners/](Prevention/swap_runners/), [Prevention/abl/](Prevention/abl/), [Prevention/main_exp/](Prevention/main_exp/), [Prevention/baselines/](Prevention/baselines/)

---

## ⑤ ε=8/255 예산 논문 실험 (2026-09)

**질문.** L∞ ≤ 8/255 예산 안의 C&W(CW-8)로 CelebA-HQ 2,824장 규모에서도 같은 결과가 나오는가?

**한 일.** 서버 두 대에 2,824장 CW-8 공격을 나눠 돌렸다(작업 훔치기 데몬 사용). 112장으로 교체 결과 평가(실험 1.3·1.4)를 냈다.

**결과** ([EXPERIMENT_STATUS_AND_HANDOVER.md](Prevention/EXPERIMENT_STATUS_AND_HANDOVER.md) 3.5절):
- CW-8 보호본은 예산을 정확히 지켰다(L∞ 8.000, PSNR 평균 37.04 dB). 다만 τ 목표에는 평균적으로 미달했다(s_id 중앙값 −0.337, s_vae 0.281).
- 실험 1.3·1.4 표의 "Ours" 는 논문에 적은 CW-8 이 아니었다. 3인코더 무예산 구형 G4 였다(L∞ 중앙 120/255, 112장 중 예산 만족 0장).
  표 3 과 표 4 가 **서로 다른 두 기법의 수치**였다.

**다음으로.** 9월 말부터는 256 해상도, 1:1 짝, PNG 전용의 단일 프로토콜(exp256)로 실험을 다시 구성했다(⑥).

**폴더.** `Prevention/` 바로 아래의 `EXPERIMENT_STATUS_AND_HANDOVER.md`, `attack_celebahq_test2824_cw8.py`, `evaluate_experiments_13_14*.py`, `attack_eot_pilot.py` 등

---

## ⑥ exp256 — 256 해상도 단일 프로토콜 (2026-09-25 ~ 11-18)

소스 200 · 타깃 200 을 1:1 로 짝짓고, 256×256 PNG 하나의 프로토콜로 7개 하위 단계를 진행했다. 단위별 상세는 [Prevention/exp256/](Prevention/exp256/) 에 있다.

| 하위 단계 | 질문 | 결과 |
|---|---|---|
| [01 예산 안 벤치마크](Prevention/exp256/01_bounded_benchmark/) | ε=8 에서 DiT 4종 비교군을 이기는가 | 옛 채점 기준 3모델 평균 CIDR 0.468 vs FaceShield ε12 0.252. 스텝 800 확정 |
| [02 예산 없는 C&W](Prevention/exp256/02_unbounded_cw/) | 예산을 없애고 τ 만 두면 | 같은 τ 에서 LPIPS 0.0321 → 0.0142. c 는 τ 의 함수이고 원본은 손실의 임계점 |
| [03 τ 지도](Prevention/exp256/03_tau_map/) | τ 평면과 학습률 | lr 0.003 확정. 눈에 보이는 노이즈는 주로 신원 항에서 나온다 |
| [04 τ 확정](Prevention/exp256/04_main_experiment/) | 비가시 구간에서 가장 센 τ | 0.65/0.65 까지 비가시. 0.70 아래로는 수익이 없다. τ_id 는 외부 인식기를 못 움직인다 |
| [05 분석](Prevention/exp256/05_analysis/) | EOT·해상도·마스크·어텐션 | EOT 는 필요. 256 입력에서 VAE 섭동은 4.4% 만 살아남는다. 1024 로 올려도 CIDR 은 오르지 않았다 |
| [06 256 행렬](Prevention/exp256/06_bench_matrix_256/) | 논문 정의 CIDR, 10모델 | DiT 0.260 vs FaceShield ε8 0.205. 10모델 전체로는 FaceShield ε12 와 비슷. Qwen 에서는 CIDR 상승과 육안 교란이 갈린다 |
| [07 VAE 공격 변형](Prevention/exp256/07_vae_attack_variants/) | VAE·마스크·신원 인코더를 바꾸면 | FLUX.2 VAE 칸은 화질 기준을 통과하고 CIDR 0.276~0.283(FaceShield ε12 0.271). 10모델 모두 이기는 칸은 없다 |

**지금까지의 결론 (11-18).**
1. DiT 편집기의 신원은 VAE 잠재로 들어간다(②③). 잠재를 직접 움직이면 합성 신원이 크게 바뀐다(05 잠재 상한).
   병목은 화소 섭동이 실제 추론 파이프라인을 지나 잠재를 얼마나 움직이느냐다.
2. 신원 항은 공격한 인코더를 쓰는 교체 모델에만 듣는다(06 신원 항 전이, 07 인코더 프로브).
   FaceShield 가 SimSwap·DiffFace 에서 강한 이유는 그 두 모델의 신원 인코더와 같은 가중치를 공격하기 때문이다.
3. CIDR 은 남은 격차의 비율이라 육안 교란보다 크게 보인다. 보호본 합성의 상당수(07 기준 절반 안팎)가 여전히 원래 인물로 인식된다(06, 07).
