# Deepfake prevention — 재현 가이드

[EXPERIMENTS.md](EXPERIMENTS.md) 의 각 단계를 다시 돌리는 방법이다. 이 문서는 이어받아 실행할 사람을 위한 것이다.

## 먼저 알아 둘 것

- **스크립트는 서버 절대경로를 그대로 쓴다.** `/data2/deepfake/...` 같은 경로는 고치지 않았다. 실행은 아래 "서버 위치"에서 한다.
  이 저장소는 코드와 문서의 사본이다. 입력 이미지, 보호본, 합성 결과, 가중치는 들어 있지 않다.
- **바꿔 둔 값** (공개 저장소에 올리면서 치환함):

| 표기 | 원래 의미 | 실행 전에 할 일 |
|---|---|---|
| `BLACKWELL_HOST` | 원격 GPU 서버(RTX PRO 6000 Blackwell) 주소, SSH 포트 2222 | `~/.ssh/config` 에 `Host BLACKWELL_HOST` 별칭을 만들거나 주소로 바꾼다 |
| `SERVER_A_HOST` | 로컬 서버(RTX A6000 × 2) 주소 | 같은 방식 |
| `$BW_PASS`, `os.environ['BW_PASS']` | 원격 서버 SSH 비밀번호 | `export BW_PASS=...` (SSH 키를 쓰면 `sshpass` 부분을 빼도 된다) |
| `<EMAIL>` | 알림 메일 주소 | 받을 주소로 바꾸거나 알림 줄을 지운다 |

## 서버 디렉터리 지도

| 서버 경로 | 내용 | 저장소 위치 |
|---|---|---|
| `/data2/deepfake/DeepFake_Prevention/Prevention/` | 6월 ~ 9월 작업 폴더 (모델 저장소 clone, 공격·평가 스크립트) | `Prevention/` |
| `…/Prevention/no_prompt_image_edit/{DiffFace,DiffSwap}` | ① DiffFace·DiffSwap 수정본 | `Prevention/no_prompt_image_edit/` |
| `…/Prevention/Instant/InstantID-faceswap` | ① InstantID C&W | `Prevention/Instant/InstantID-faceswap/` |
| `…/Prevention/qwen_edit_attack` | ② Qwen VAE 공격 | `Prevention/qwen_edit_attack/` |
| `…/Prevention/cross_model_ablation` | ③ 채널 절제 | `Prevention/cross_model_ablation/` |
| `…/Prevention/swap_runners` | ④ 교체 모델 실행기와 단계 드라이버 | `Prevention/swap_runners/` |
| `…/Prevention/<모델 폴더>` | 비교 방어·교체·편집 모델 원본 clone | `Prevention/baselines/` (주소·커밋·패치만) |
| `/data2/deepfake/main_exp/` | ④ 손실 설계 기록과 쌍 목록 | `Prevention/main_exp/` |
| `/data2/deepfake/abl/` | ④ 인코더 절제 G3a·G3b 기록 | `Prevention/abl/` |
| `/data2/deepfake/exp256/` | ⑥ 256 실험 전체 | `Prevention/exp256/<단위>/` (대응표는 [exp256/README.md](Prevention/exp256/README.md)) |
| `/data2/deepfake/face_swap_dataset/` | 소스·타깃 원본(CelebA-HQ, VGGFace2-HQ)과 `meta/` | 없음 |
| `/data2/FaceDataset/CelebA_HQ/1024` | CelebA-HQ 1024 원본, `CelebA-HQ-to-CelebA-mapping.txt` | 없음 |
| 원격 `~/Proactive_Defense/` | 원격 서버의 작업 폴더 (DiT 스왑, 일부 공격) | 각 단계 스크립트가 rsync 로 올려 실행 |

## 실행 환경

| 환경 (인터프리터 `<경로>/bin/python`) | Python | 쓰는 곳 |
|---|---|---|
| `~/miniforge3/envs/instantid` | 3.10 | C&W 공격 전체 (`attack_*.py`, 로컬·원격 같은 이름), inswapper |
| `/data2/cache/pipeline/envs/frscore` | 3.11 | exp256 실행 틀과 채점 (`run_cells.py`, `score_*.py`) |
| `/data2/cache/pipeline/envs/protect_image` | 3.11 | Qwen-Image-Edit 공격·평가(②), 원격 DiT 스왑(원격 `~/Proactive_Defense/envs/protect_image`) |
| `/data2/cache/pipeline/envs/instantid_faceswap` | 3.10 | InstantID-faceswap C&W(①), ② 의 InsightFace 평가 |
| `~/miniforge3/envs/comfy` | 3.10 | exp256 표·그리드, 논문 정의 CIDR 채점 |
| `~/miniforge3/envs/DiffFace` | 3.9 | DiffFace |
| `~/miniforge3/envs/diffswap_env` | 3.8 | DiffSwap |
| `~/miniforge3/envs/simswap` | 3.10 | SimSwap, GHOST |
| `~/miniforge3/envs/blendface` | 3.10 | BlendSwap, DiffSwap 검출 보강 |
| `~/miniforge3/envs/facefusion` | 3.12 | UniFace (CPU ONNX) |
| `~/miniforge3/envs/ip-adapter` | 3.10 | IP-Adapter-FaceID |
| `/data2/cache/pipeline/envs/instantid_official` | 3.10 | InstantID (교체 모델) |
| `~/miniforge3/envs/faceshield` | 3.8 | FaceShield 비교군 |
| `~/miniforge3/envs/omnigen2` | 3.11 | OmniGen2 절제(③) |
| `/data2/cache/pipeline/envs/bagel` | 3.11 | BAGEL 절제(③) |
| `/data2/cache/pipeline/envs/venv_qwen21_flux3` | 3.12 | 11-18 에 설치한 다음 세대 모델(아직 실험에 쓰지 않음) |

교체 모델별 실행기와 환경은 [Prevention/swap_runners/README.md](Prevention/swap_runners/README.md),
비교군과 원본 저장소 커밋은 [Prevention/baselines/README.md](Prevention/baselines/README.md) 에 있다.

## 데이터와 가중치

- **CelebA-HQ**: 원본 `/data2/FaceDataset/CelebA_HQ/1024`.
  - 실험용 소스·타깃은 `/data2/deepfake/face_swap_dataset/{source_celeba,target_celeba}` 에 있다.
  - 256 판은 `/data2/deepfake/exp256/{src256,tgt256}/celeba` 다.
  - 짝 목록은 [Prevention/exp256/common/data/csv/](Prevention/exp256/common/data/csv/) 에 있다(정본 200쌍, val50, test200).
- **VGGFace2-HQ**: `/data2/deepfake/face_swap_dataset/{source_vgg,target_vgg}`.
- **공격용 신원 인코더**: `/data2/deepfake/arcface_w600k_r50.onnx`(r50), `/data2/deepfake/irse101.tar`(IRSE-101).
  원격 서버에서는 `/tmp/` 사본을 쓴다.
- **VAE**: Hugging Face `Qwen/Qwen-Image-Edit-2511`(vae), `black-forest-labs/FLUX.2-klein-9B`(vae). `from_pretrained` 로 받는다.
- **채점 인코더**: IR-SE50 `…/Prevention/REFace/Other_dependencies/arcface/model_ir_se50.pth`, ArcFace antelopev2(InsightFace).
- **Qwen 머리 교체 LoRA**: `bfs_head_v5_2511_original.safetensors`(2511), `bfs_head_v4_qwen_image_edit_2509.safetensors`(2509).
- 교체·비교 모델 가중치는 각 원본 저장소 README 의 안내를 따른다. 실험 전 파일 지문 대조는 `Prevention/swap_runners/check_pins.sh` + `Prevention/main_exp/file_pins.txt` 로 한다.

## 단계별 실행

### ① InstantID C&W, DiffSwap

```bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
/data2/cache/pipeline/envs/instantid_faceswap/bin/python compare_protection.py

# DiffSwap 1:1 쌍 모드 (작업 디렉터리에 data/portrait_jpg/{source,target}/<id>.png)
cd /data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
DIFFSWAP_PAIRED=1 DIFFSWAP_GPU=0 DIFFSWAP_SEED=0 ~/miniforge3/envs/diffswap_env/bin/python pipeline.py
```

### ② Qwen VAE 공격

```bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack
PY=/data2/cache/pipeline/envs/protect_image/bin/python
CUDA_VISIBLE_DEVICES=0 SHARD=0 NSHARDS=2 VAE_GROUP=qwen $PY celeba_study/attack_celebahq.py
CUDA_VISIBLE_DEVICES=1 SHARD=1 NSHARDS=2 VAE_GROUP=qwen $PY celeba_study/attack_celebahq.py
```

평가와 τ 선정은 [qwen_edit_attack/README.md](Prevention/qwen_edit_attack/README.md) 의 "먼저 읽을 문서" 순서를 따른다.

### ③ 채널 절제

```bash
cd /data2/deepfake/DeepFake_Prevention/Prevention
BASE=Qwen/Qwen-Image-Edit-2511 LORA_W=bfs_head_v5_2511_original.safetensors \
  /data2/cache/pipeline/envs/protect_image/bin/python qwen_edit_attack/eval/channel_ablation.py
~/miniforge3/envs/omnigen2/bin/python cross_model_ablation/omnigen2_ablation.py
```

Step1X-Edit·BAGEL 판은 각 원본 저장소 안에서 돌린다([cross_model_ablation/README.md](Prevention/cross_model_ablation/README.md)).

### ④ 10종 벤치마크, 인코더 절제

```bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
bash driver_g3_ablation.sh        # G3a·G3b 절제: 원격 공격(attack_ensemble.py) → 로컬 교체 4종 → 메일
```

손실 설정은 [MAIN_EXPERIMENT_PLAN.md](Prevention/MAIN_EXPERIMENT_PLAN.md) 2절, 드라이버 목록은 [swap_runners/README.md](Prevention/swap_runners/README.md) 에 있다.

### ⑤ 2,824장 CW-8

```bash
cd /data2/deepfake/DeepFake_Prevention/Prevention
bash launch_attack_serverA.sh     # 로컬 GPU 0·1 에 샤드 0·1
bash launch_attack_blackwell.sh   # 원격에서 실행: 샤드 2 (원격 ~/Proactive_Defense)
python3 auto_work_steal_daemon.py # 양방향 rsync, 먼저 끝난 쪽이 남은 샤드를 거꾸로 가져감
bash check_attack_status.sh       # 진행 확인
```

### ⑥ exp256

모든 런은 체크리스트 → 파일럿 → 본실험 순서다([common/README.md](Prevention/exp256/common/README.md)).

```bash
cd /data2/deepfake/exp256
python preflight.py runs/<런>/config.json pilot
python run_cells.py runs/<런>/config.json pilot
python pilot_report.py runs/<런>/config.json
bash supervise.sh runs/<런>/config.json main
```

단위별 명령(본실험 `run_main.sh`, 원격 DiT 스왑 `run_cidr_cells.py`, 10모델 행렬 채점, test200 벤치마크, 요인 실험)은 각 단위 README 의 "실행" 절에 있다:
[01](Prevention/exp256/01_bounded_benchmark/README.md) ·
[02](Prevention/exp256/02_unbounded_cw/README.md) ·
[03](Prevention/exp256/03_tau_map/README.md) ·
[04](Prevention/exp256/04_main_experiment/README.md) ·
[05](Prevention/exp256/05_analysis/README.md) ·
[06](Prevention/exp256/06_bench_matrix_256/README.md) ·
[07](Prevention/exp256/07_vae_attack_variants/README.md)

## 주의

- 06 `tau_deep_256` 의 DiT 스왑은 같은 쌍의 본실험 스왑과 픽셀 값이 달랐다(원인 미확인). 다른 런의 스왑을 한 표에 섞지 않는다.
- c 이진탐색 상한이 40 인 자산(11-05 이전)과 10 인 자산의 L2·L∞ 를 나란히 비교하지 않는다.
- CIDR 은 11-10 이전과 이후의 계산 방식이 다르다. 이후 것이 논문 정의다([exp256/common/README.md](Prevention/exp256/common/README.md)).
