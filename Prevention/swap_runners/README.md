# swap_runners — 얼굴 교체 모델 실행기와 단계 드라이버 (2026-08 ~ 09)

보호본(또는 원본) 소스 × 타깃 쌍을 받아 각 얼굴 교체 모델로 합성하는 실행기 모음이다.
8~9월 벤치마크(스왑 모델 10종 라인업, ID 인코더 절제 G2~G4, n=100·112 실험)에서 썼고,
11월 exp256 256 해상도 벤치마크 행렬도 같은 실행기를 불러 쓴다.

## 모델별 실행기

| 모델 | 1:1 쌍 실행기 | 환경 |
|---|---|---|
| SimSwap | `swap_simswap_pair.py` | `~/miniforge3/envs/simswap` |
| inswapper | `swap_inswapper_pair.py` | `~/miniforge3/envs/instantid` |
| BlendSwap | `swap_blendswap_pair.py` | `~/miniforge3/envs/blendface` |
| GHOST | `swap_ghost_pair.py` | `~/miniforge3/envs/simswap` |
| HifiFace | `swap_hififace_pair.py` | (스크립트 상단 참조) |
| UniFace | `swap_uniface_pair.py` | `~/miniforge3/envs/facefusion` (CPU ONNX) |
| DiffFace | `swap_dfface_pair.sh` | `~/miniforge3/envs/DiffFace` |
| DiffSwap | `swap_dfswap.sh` | `~/miniforge3/envs/diffswap_env` |
| InstantID | `swap_instantid_pair.py` | `/data2/cache/pipeline/envs/instantid_official` |
| IP-Adapter (FaceID) | `swap_ipadapter_pair.py` | `~/miniforge3/envs/ip-adapter` |

`*_pair` 가 붙지 않은 것은 초기 버전(단일 타깃)이다. Qwen-Image-Edit·FLUX.2-klein 등 DiT 모델은
원격 GPU 서버(Blackwell)에서 돌렸고, 그 드라이버가 `driver_bw.sh`, `driver_*_vae*.sh`, `stage_to_blackwell.py` 다.

## 단계 드라이버

| 파일 | 내용 |
|---|---|
| `driver_g3_ablation.sh`, `driver_stage3_g3b.sh`, `driver_g4*.sh` | ID 인코더 절제 G2~G4 (확정: G3b) |
| `driver_lambda.sh`, `driver_tau_*.sh` | λ 비율, τ 스윕 |
| `driver_enc_single.sh`, `driver_enc100.sh`, `driver_n100_irse.sh`, `driver_abl_single.sh` | 단일 인코더·n=100 실험 |
| `driver_swap112*.sh`, `driver_pilot111.sh` | n=112 본 실험 |
| `driver_cw8_pilot.sh` | ε=8/255 예산 C&W 파일럿 |
| `supervisor.sh`, `watchdog.sh`, `status.py`, `notify.py` | 감시·재시작·진행 확인·메일 알림 |
| `check_pins.sh` | 실험 전 코드·가중치 파일 지문 대조 (무단 변경 방지) |

## 주의

- 원격 서버 주소는 `BLACKWELL_HOST`, 비밀번호는 `$BW_PASS` 로 바꿔 두었다.
- 스크립트 안의 절대경로(`/data2/deepfake/...`)는 서버 기준이다. 실행은 서버 원위치에서 한다.
