# common — 실행 틀, 공용 채점, 평가셋, 운영 문서

01~07 단위가 함께 쓰는 파일이다. 서버 위치는 모두 `/data2/deepfake/exp256/` 바로 아래이다.

## 실행 틀 — 체크리스트 → 파일럿 → 본실험

10월 중순(03 단위)부터 모든 런을 아래 순서로 돌렸다. 한 단계라도 통과하지 못하면 다음 단계로 넘어가지 않는다.

```bash
cd /data2/deepfake/exp256
python preflight.py runs/<런>/config.json pilot      # 체크리스트 자동 점검 → runs/<런>/checklist_<시각>.md
python run_cells.py runs/<런>/config.json pilot      # 파일럿 (칸마다 1~2장)
python pilot_report.py runs/<런>/config.json         # 파일럿 보고서 → runs/<런>/pilot_report_<시각>.md
python preflight.py runs/<런>/config.json main
bash supervise.sh runs/<런>/config.json main         # 본실험: run_cells.py 를 띄우고 죽으면 재개
bash status.sh                                       # 진행 상황
```

| 파일 | 내용 |
|---|---|
| [CHECKLIST.md](CHECKLIST.md) | 체크리스트 항목 (설정 일치, 짝짓기, 인코더, 저장 형식 등) |
| [RUNBOOK.md](RUNBOOK.md) | 운영 매뉴얼: 로그 위치, 디렉터리 구조, 재시작 방법 |
| [MAIN_SETUP.md](MAIN_SETUP.md) | 04 단위 본실험(τ 0.65/0.65)의 설정·환경 전체 명세 |
| [EXPERIMENT_SETUP_slides.md](EXPERIMENT_SETUP_slides.md) | 실험 설정 발표 자료 원고 |
| `scripts/run_cells.py`, `run_pool.py` | config 의 칸(또는 이미지)을 GPU 에 나눠 공격 실행 |
| `scripts/preflight.py`, `pilot_report.py` | 실험 전 점검, 파일럿 보고서 |
| `scripts/supervise.sh`, `status.sh` | 감시, 진행 확인 |

## 채점

| 파일 | 내용 |
|---|---|
| `scripts/score_paper_cidr.py` | **11-10 이후 정본 채점기.** CIDR 을 Baek et al. ICML 2026 정의 그대로 계산한다(IR-SE50, 장별 `max(0, 1−L_c/L_p)` 평균, 필터 없음). 벤치마크 공개 코드(`pdbench`)의 함수를 import 해서 쓴다 |
| `scripts/score_all.py` | 10월까지 쓴 통합 채점 (PSNR·SSIM·LPIPS·FID, 옛 CIDR) |
| `scripts/calc_fr_threshold.py`, `calc_fr_threshold_facenet.py` | 얼굴 인식 임계값 교정. 결과: IR-SE50 FAR0.1% = 0.322, EER = 0.187, ArcFace FAR0.1% = 0.238 |
| `scripts/verify_pairing.py`, `check_dup_faces.py`, `build_eval_extra.py` | 짝짓기 검증, 중복 얼굴 검사, 평가셋 보충 |
| `tools/make_cidr_ism_table.py`, `make_psnr_ssim_table.py`, `make_idrec_table.py`, `make_swapdist_table.py` | 논문 형식 표 생성 |
| `tools/make_grid5.py` | 5열 그리드(원본 소스 / 보호본 소스 / 타깃 / 원본 합성 / 보호본 합성) |

옛 CIDR 은 논문 정의와 세 가지가 달랐다. 인코더가 antelopev2 였고, 평균 ISM 두 개로 한 번만 계산했고, clean cos ≥ 0.238 필터를 걸었다.
11-10 에 논문 정의로 바꿨다. 01~05 단위 README 의 CIDR 은 옛 방식으로 낸 값이니 단위 사이 비교에 쓰지 않는다.

## 평가셋

| 경로 | 내용 |
|---|---|
| `data/csv/clean_celeba.csv` | 정본 200쌍 (소스 앞 200 ↔ 타깃 뒤 200, 역순 1:1) |
| `data/csv/clean_celeba_val50.csv`, `clean_celeba_test200.csv` | 11-15 분할: τ 선정에 쓴 50쌍(검증)과, 그 신원을 뺀 200쌍(테스트) |
| `data/split_celeba/` | 분할 명세 (pairs.csv, manifest.csv, checks.json, README). 이미지는 올리지 않음 |
| `data/ids_*.txt` | 런별 이미지 목록 |
| `tools/build_split_celeba.py` | 분할 생성 |

## 원격 서버 실행

DiT 모델(Qwen-Image-Edit 2509/2511, FLUX.2-klein 4B/9B)로 하는 스왑과 일부 공격은 원격 GPU 서버(Blackwell)에서 돌렸다.

| 파일 | 내용 |
|---|---|
| `tools/remote_swap/qwen_batch_lora_pair.py`, `klein_swap_pair.py`, `pairs_util.py` | 원격에서 실행하는 1:1 스왑 스크립트. Qwen 은 BFS 머리 교체 LoRA 를 붙인다 |
| `tools/bw_assist.py`, `bw_wait_then_assist.sh`, `polite_wait_bw.py`, `polite_gpu.py` | 원격 작업 분배, 다른 사용자 작업에 양보 |
| `tools/notify_mail.py`, `notify_mail_attach.py`, `watch_and_mail.sh` | 단계 완료 메일 알림 (주소는 `<EMAIL>` 로 바꿔 둠) |
| `tools/newgen/` | 11-18 에 설치한 다음 세대 모델(Qwen-Image 2.1 / FLUX 3 Klein) 환경. 본실험에는 아직 쓰지 않았다 |

## 환경

| 용도 | 환경 |
|---|---|
| 공격 (attack_cw_*.py) | `~/miniforge3/envs/instantid` (로컬·원격 같은 이름) |
| 채점·실행 틀 | `/data2/cache/pipeline/envs/frscore` |
| 원격 DiT 스왑 | 원격 `~/Proactive_Defense/envs/protect_image` |
| 표·그리드 | `~/miniforge3/envs/comfy` |
| GAN·Diffusion 스왑 | [../../swap_runners/README.md](../../swap_runners/README.md) 의 모델별 환경 |
