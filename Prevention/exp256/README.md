# exp256 — 256 해상도 신원 보호 실험 (2026-09 ~ 11)

서버 작업 폴더 `/data2/deepfake/exp256/` 하나에서 9월 말부터 11월 중순까지 돌린 실험을
**실험 단위 7개 + 공용 1개**로 나눠 올린 것이다. 서버에서는 스크립트·런·결과가 한 폴더에 섞여 있었다.

- 입력: 256×256 얼굴 이미지, 소스 200장과 타깃 200장을 1:1로 짝지음 (CelebA-HQ, VGGFace2-HQ)
- 보호 대상: 얼굴 교체 모델에 신원을 넘겨주는 **소스 이미지**
- 공격: C&W L2 섭동. Qwen-Image-Edit VAE 잠재의 얼굴 영역 코사인 항(τ_vae)과 ArcFace 신원 항(τ_id)을 hinge 로 묶는다.
- 평가: 보호본으로 합성한 결과가 원래 신원을 얼마나 잃었는지 본다. 지표는 ISM, CIDR(Baek et al. ICML 2026 정의), 얼굴 인식 통과율, PSNR·SSIM·LPIPS 이다.

## 단위

| 폴더 | 기간 | 질문 | 한 줄 결론 |
|---|---|---|---|
| [common/](common/) | 전 기간 | — | 실행 틀, 공용 채점, 평가셋 목록, 운영 문서 |
| [01_bounded_benchmark/](01_bounded_benchmark/) | 09-25 ~ 10-05 | ε=8 예산 안에서 비교 방어를 이기는가 | DiT 3모델 평균에서 이김. 스텝 800 확정 |
| [02_unbounded_cw/](02_unbounded_cw/) | 10-06 ~ 10-13 | 예산을 없애고 τ 제약만 두면 어떻게 되나 | c 는 τ 로 정해지고, 눈에 띄는 노이즈는 주로 신원 항에서 나온다 |
| [03_tau_map/](03_tau_map/) | 10-14 ~ 10-23 | τ 두 축의 지도와 학습률 | 학습률 0.003. 파일럿 → 체크리스트 → 본실험 절차 확립 |
| [04_main_experiment/](04_main_experiment/) | 10-24 ~ 11-04 | 비가시 구간에서 τ 조합을 확정한다 | 0.65/0.65 확정. τ_id 는 외부 인식기를 움직이지 못함 |
| [05_analysis/](05_analysis/) | 11-05 ~ 11-10 | EOT·해상도·마스크가 효과에 기여하는가 | EOT 는 필요. 1024 전환과 어텐션 마스크는 이득 없음 |
| [06_bench_matrix_256/](06_bench_matrix_256/) | 11-10 ~ 11-13 | 10모델 × 비교군 전체 행렬. 256 에서 τ 를 깊게 밀면? | DiT 에서만 우세. 지표 상승이 육안 교란과 갈림 |
| [07_vae_attack_variants/](07_vae_attack_variants/) | 11-12 ~ 11-18 | VAE·마스크·신원 인코더를 바꿔 FaceShield ε12 를 이길 수 있나 | FLUX VAE 칸은 화질에서 이기고 CIDR 은 비슷. 모든 모델을 이기는 칸은 없음 |

시간 순서대로 읽으면 연구 흐름이 된다. 저장소 전체의 흐름은 [../../EXPERIMENTS.md](../../EXPERIMENTS.md),
재현 절차는 [../../REPRODUCE.md](../../REPRODUCE.md) 에 있다.

## 나눈 기준

1. **런 폴더(`runs/<이름>/`)** 는 이름 목록으로 단위에 배정했다. 각 단위 README 의 "런" 표가 그 목록이다.
2. **루트 스크립트와 문서**는 서버 파일의 수정일로 배정했다. 구간 경계는 10-05, 10-13, 10-23, 11-04, 11-09, 11-13 이다.
   위 표의 기간은 런이 실제로 돌아간 기간이라 경계와 하루 이틀 겹칠 수 있다.
   여러 단위가 함께 쓰는 실행 틀과 채점 스크립트는 `common/` 에 모았다.
   (`run_cells.py`, `preflight.py`, `score_all.py`, `score_paper_cidr.py` 등)
3. **결과(`results/`)** 는 이름이 런 이름으로 시작하면 그 런의 단위로 보냈다. `matrix256*` 은 06 으로 보냈고, 나머지는 수정일로 나눴다.
4. **셀 폴더**(`pilot/`, `timing/`, `tau/`, `one/`, `s1/`)는 목록 파일만 `cells/` 아래에 두었다.

## 올리지 않은 것

- 이미지 산출물(보호본, 합성 결과, 그리드 대부분), 로그, 가중치, 이미지별 json. 서버 원위치에 있다.
- `_archive/`: 무효가 된 산출물 보관소라 통째로 뺐다.
  - JPEG 기반 산출물 (09-29 폐기): 소스를 JPEG 로 다시 저장하면서 압축 손실이 섭동에 얹혔다. 그 결과 PNG 기준 L∞ 가 예산을 넘었다.
  - 정순 짝짓기 산출물 (10-05 폐기): 드라이버가 설계(역순 짝)와 반대로 짝을 지었다. 200쌍 전부 틀렸다.
  - `ours8` / `ours12`: τ 재선정 전의 옛 설정(τ_vae 0.10 / τ_id −0.50, 200스텝)이다. 수치는 01 의 결과 CSV 에 남아 있다.

## 서버 위치와의 대응

| 저장소 | 서버 |
|---|---|
| `<단위>/scripts/<파일>`, `<단위>/<파일>.md` | `/data2/deepfake/exp256/<파일>` |
| `<단위>/runs/<런>/` | `/data2/deepfake/exp256/runs/<런>/` |
| `<단위>/results/<파일>` | `/data2/deepfake/exp256/results/<파일>` |
| `<단위>/cells/<셀>/` | `/data2/deepfake/exp256/<셀>/` |
| `common/data/{csv,val,split_celeba}/`, `common/data/ids_*.txt` | `/data2/deepfake/exp256/{csv,val,split_celeba}/`, `/data2/deepfake/exp256/ids_*.txt` |
| `common/tools/` | `/data2/deepfake/exp256/tools/` |

스크립트는 서버 절대경로(`/data2/deepfake/exp256`, `/data2/deepfake/DeepFake_Prevention/Prevention`)를 그대로 쓴다.
**서버 원위치에서 실행해야 한다.** 원격 GPU 서버 주소는 `BLACKWELL_HOST`, 비밀번호는 `$BW_PASS`, 메일 주소는 `<EMAIL>` 로 바꿔 두었다.
