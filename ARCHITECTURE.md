# Deepfake prevention — 저장소 지도

[KNU_AI_Safety_Lab](https://github.com/Moment-Archive/KNU_AI_Safety_Lab) 색인에서 시작해 이 저장소의 문서, 단계별 폴더, 서버 원본까지 어떻게 이어지는지 한 장으로 정리했다.
연구 내용은 [EXPERIMENTS.md](EXPERIMENTS.md), 실행 방법은 [REPRODUCE.md](REPRODUCE.md) 에 있다.

## 1. 찾아가는 길

위에서 아래로 따라 내려가면 된다. 화살표에는 어디를 눌러 넘어가는지 적었다.

```mermaid
flowchart TD
    KNU["KNU_AI_Safety_Lab<br/>색인 저장소, README 만 있음"]
    OTHER["다른 프로젝트 저장소 5개<br/>Reconstruction_Error · master_replica<br/>domain_composition_fake_detection<br/>DeepFake__Dataset · dinov2_layer_cnn_deepfake"]
    DP["Deepfake_prevention<br/>이 저장소의 README"]
    EXP["EXPERIMENTS.md<br/>무엇을 왜 했고 무엇을 알았나"]
    REP["REPRODUCE.md<br/>어떻게 다시 돌리나"]
    PREV["Prevention/ 아래 단계 폴더<br/>① Instant · no_prompt_image_edit<br/>② qwen_edit_attack<br/>③ cross_model_ablation<br/>④ swap_runners · abl · main_exp · baselines<br/>⑤ Prevention/ 바로 아래 문서·스크립트"]
    E256["Prevention/exp256/<br/>README 의 단위 표"]
    UNIT["단위 폴더 common · 01 ~ 07<br/>README: 질문 → 설정 → 결과 → 결론 → 파일 → 실행"]

    subgraph SRV["서버 원본 (GitHub 에 없음)"]
        S1["6 ~ 9월 작업 폴더<br/>/data2/deepfake/DeepFake_Prevention/Prevention"]
        S2["④ 기록<br/>/data2/deepfake/main_exp, abl"]
        S3["⑥ 작업 폴더<br/>/data2/deepfake/exp256"]
        S4["데이터<br/>face_swap_dataset, CelebA_HQ"]
        S5["원격 GPU 서버<br/>~/Proactive_Defense"]
    end

    KNU -->|"README 표의 DeepFake_Prevention 행"| DP
    KNU -.-> OTHER
    DP -->|"README 의 실험 기록 절"| EXP
    DP -->|"README 의 실험 기록 절"| REP
    EXP -->|"단계 ① ~ ⑤ 끝의 폴더 링크"| PREV
    EXP -->|"단계 ⑥ 의 표"| E256
    E256 --> UNIT
    PREV -.->|"코드·문서 사본"| S1
    PREV -.->|"코드·문서 사본"| S2
    UNIT -.->|"코드·문서 사본"| S3
    REP -->|"서버 디렉터리 지도, 단계별 명령"| SRV
```

처음 볼 때 읽는 순서:

1. [EXPERIMENTS.md](EXPERIMENTS.md) 의 "한눈에" 표로 여섯 단계를 훑는다.
2. 궁금한 단계의 절을 읽는다. 각 절의 끝에 그 단계의 폴더 링크가 있다.
3. ⑥ 은 [Prevention/exp256/README.md](Prevention/exp256/README.md) 의 단위 표로 들어간다. 단위 README 는 모두 같은 순서(질문, 설정, 결과, 결론, 파일, 실행)로 되어 있다.
4. 다시 돌려야 할 때는 [REPRODUCE.md](REPRODUCE.md) 를 본다. 스크립트는 서버 절대경로를 그대로 쓰므로 서버 원위치에서 실행한다.

## 2. 연구 흐름

화살표의 글은 EXPERIMENTS.md 각 절의 "다음으로"에서 옮겼다.

```mermaid
flowchart TD
    A["① 첫 보호 실험 · 2026-06<br/>DiffFace·DiffSwap 환경, InstantID C&W"]
    B["② Qwen-Image-Edit 의 VAE 경로 · 07<br/>Qwen 은 신원을 VAE 잠재로 읽는다"]
    C["③ 모델 간 채널 절제 · 07<br/>편집 모델 6개 모두 VAE 경로가 신원을 정한다"]
    D["④ 교체 모델 10종 벤치마크 · 08<br/>신원 항을 인코더 3개 앙상블로 확정"]
    E["⑤ ε=8/255 논문 실험 · 09<br/>표의 Ours 가 서로 다른 두 기법이었다"]

    subgraph F["⑥ exp256 · 256 해상도 단일 프로토콜 · 09-25 ~ 11-18"]
        direction LR
        U1["01 예산 안"] --> U2["02 예산 없음"] --> U3["03 τ 지도"] --> U4["04 τ 확정"]
        U4 --> U5["05 분석"] --> U6["06 256 행렬"] --> U7["07 VAE 변형"]
    end

    A -->|"ArcFace 를 쓰지 않는 범용 편집기로"| B
    B -->|"Qwen 만의 성질인지 확인"| C
    C -->|"GAN·Diffusion 과 DiT 를 함께 다루는 벤치마크로"| D
    D -->|"손실 확정, 논문 규모 실험으로"| E
    E -->|"256 · 1:1 짝 · PNG 전용으로 다시 구성"| F
```

| 단계 | 기간 | 알게 된 것 | 폴더 |
|---|---|---|---|
| ① 첫 보호 실험 | 06 | DiffFace·DiffSwap 실행 환경을 구축했다. InstantID 에서 ArcFace 임베딩을 C&W 로 크게 움직일 수 있었다 | [Instant/InstantID-faceswap](Prevention/Instant/InstantID-faceswap/), [no_prompt_image_edit](Prevention/no_prompt_image_edit/) |
| ② Qwen VAE 경로 | 07 | Qwen 은 신원을 VAE 잠재로 읽는다. ArcFace 공격은 무력하고, VAE 잠재 공격이 통한다 | [qwen_edit_attack](Prevention/qwen_edit_attack/) |
| ③ 채널 절제 | 07 | 편집 모델 6개 모두 VAE 경로가 얼굴 신원을 정한다 | [cross_model_ablation](Prevention/cross_model_ablation/) |
| ④ 10종 벤치마크 | 08 | 신원 항을 인코더 3개 앙상블로 확정(G3b). 평가 인코더 누수를 찾아 없앴다 | [swap_runners](Prevention/swap_runners/), [abl](Prevention/abl/), [main_exp](Prevention/main_exp/), [baselines](Prevention/baselines/) |
| ⑤ 논문 실험 | 09 | 표에 쓰인 "Ours" 가 서로 다른 두 기법이었다는 정합성 문제를 발견했다 | [EXPERIMENT_STATUS_AND_HANDOVER.md](Prevention/EXPERIMENT_STATUS_AND_HANDOVER.md) 등 `Prevention/` 바로 아래 |
| ⑥ exp256 | 09-25 ~ 11-18 | DiT 에서는 앞서지만, 10모델 전체에서 FaceShield ε12 를 모두 이기는 구성은 아직 없다 | [exp256](Prevention/exp256/) |

단계별 수치는 EXPERIMENTS.md 에 있다.
CIDR 은 11월부터 Baek et al. ICML 2026 정의를 쓴다. 그 전 단계의 CIDR 은 계산 방식이 달라 단계끼리 비교하지 않는다.

## 3. 무엇이 어디에 있나

| 위치 | 들어 있는 것 |
|---|---|
| 이 저장소 | 공격·평가·실행 스크립트, 실험 문서, 결과 표와 요약, 그림 일부 |
| 서버에만 | 보호본·합성 결과 이미지 대부분, 로그, 가중치, 이미지별 json, 데이터셋 원본, 5 MB 넘는 파일, exp256 의 `_archive/`(무효가 된 산출물) |
| 어디에도 올리지 않음 | 논문 원고와 원고 작성용 인수인계 문서 |

- 바깥 모델 저장소(SimSwap, FaceShield 등)의 원본 코드는 올리지 않았다. [Prevention/baselines/](Prevention/baselines/) 에 주소, 커밋, 패치만 있다.
- 공개하면서 서버 주소, 비밀번호, 메일 주소를 `BLACKWELL_HOST`, `SERVER_A_HOST`, `$BW_PASS`, `<EMAIL>` 로 바꿨다. 실행 전에 되돌리는 방법은 [REPRODUCE.md](REPRODUCE.md) 의 "먼저 알아 둘 것"에 있다.
- GitHub 경로와 서버 경로의 자세한 대응은 [REPRODUCE.md](REPRODUCE.md) 의 "서버 디렉터리 지도"와 [Prevention/exp256/README.md](Prevention/exp256/README.md) 의 "서버 위치와의 대응"에 있다.
- 최상위 `GAN/`, `InstantID/` 와 `Prevention/` 아래 ComfyUI, DiffFace, DiffSwap, facefusion, InstantID, IP-Adapter, SimSwap, neutral_distribution 은 이 실험 기록을 정리하기 전부터 있던 모델 사본이다.
