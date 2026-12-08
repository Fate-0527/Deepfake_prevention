# 체크리스트 — vmid256_n20 [main]  2026-11-17 02:50:17

- 목적: FaceShield ε12 를 지표로 이기려면 VAE 인코더·얼굴 마스크·신원 인코더를 각각 무엇으로 할지 정한다. 세 요인을 한 번에 바꾼 앞선 실험들(FLUX+마스크 해제 동시 적용)의 교란을 풀어 요인별 효과를 본다.
- 질문: 8칸 각각의 보호본 화질(PSNR·SSIM), 합성 교란(ISM·CIDR·합성 PSNR/SSIM), 보호본 합성 얼굴 인식(ArcFace·VGG-Face·FAR 0.1% 인식률)이 FaceShield ε12 대비 어디인가 — 요인별로 어느 수준이 이기는가(N=20).

## 설정표

| 칸 | eps | eot_min | steps | bsearch | c_init | lr | es_patience | es_tol | log_steps | r50_only | w_vae | w_id | eot_k | seed | tau_vae | tau_id | vae | no_face_mask | irse_only | intent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QMR | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 7730 | 0.35 | -0.4 | qwen | False | False | {'why': 'VAE Qwen τ_vae 0.35 · 얼굴 마스크 켬(얼굴영역 잠재 cos) · 신원 w600k_r50 τ_id -0.40'} |
| QMI | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | False | 1.0 | 1.0 | 4 | 7730 | 0.35 | -0.4 | qwen | False | True | {'why': 'VAE Qwen τ_vae 0.35 · 얼굴 마스크 켬(얼굴영역 잠재 cos) · 신원 IRSE-101(FaceShield 와 같은 가중치·전처리) τ_id -0.40'} |
| QNR | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 7730 | 0.35 | -0.4 | qwen | True | False | {'why': 'VAE Qwen τ_vae 0.35 · 얼굴 마스크 끔(잠재 전체 cos) · 신원 w600k_r50 τ_id -0.40'} |
| QNI | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | False | 1.0 | 1.0 | 4 | 7730 | 0.35 | -0.4 | qwen | True | True | {'why': 'VAE Qwen τ_vae 0.35 · 얼굴 마스크 끔(잠재 전체 cos) · 신원 IRSE-101(FaceShield 와 같은 가중치·전처리) τ_id -0.40'} |
| FMR | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 7730 | 0.1 | -0.4 | flux2 | False | False | {'why': 'VAE FLUX.2 τ_vae 0.10 · 얼굴 마스크 켬(얼굴영역 잠재 cos) · 신원 w600k_r50 τ_id -0.40'} |
| FMI | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | False | 1.0 | 1.0 | 4 | 7730 | 0.1 | -0.4 | flux2 | False | True | {'why': 'VAE FLUX.2 τ_vae 0.10 · 얼굴 마스크 켬(얼굴영역 잠재 cos) · 신원 IRSE-101(FaceShield 와 같은 가중치·전처리) τ_id -0.40'} |
| FNR | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 7730 | 0.1 | -0.4 | flux2 | True | False | {'why': 'VAE FLUX.2 τ_vae 0.10 · 얼굴 마스크 끔(잠재 전체 cos) · 신원 w600k_r50 τ_id -0.40'} |
| FNI | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | False | 1.0 | 1.0 | 4 | 7730 | 0.1 | -0.4 | flux2 | True | True | {'why': 'VAE FLUX.2 τ_vae 0.10 · 얼굴 마스크 끔(잠재 전체 cos) · 신원 IRSE-101(FaceShield 와 같은 가중치·전처리) τ_id -0.40'} |

이미지 20장: img00000011 img00000009 img00000006 img00000012 img00000045 img00000027 img00000028 img00000047 img00000017 img00000038 img00000025 img00000002 img00000018 img00000010 img00000039 img00000023 img00000032 img00000016 img00000019 img00000050

## 점검 결과

| 항목 | 결과 | 내용 |
|---|---|---|
| A1 | PASS | 모든 설정 키가 공격 스크립트의 인자로 존재 |
| A1 | PASS | 비교대상(t5_v035i005 — 같은 하이퍼·시드 규약(img00000025 seed 17730). r50_only·vae·마스크·τ 는 칸마다 의도적으로 다름)과 12개 값 일치 |
| A2 | PASS | 조기 종료 켜짐 (patience=8) |
| A3 | PASS | 모든 칸에서 항의 켜짐/꺼짐이 가중치와 일치 |
| A5 | PASS | seed=7730 |
| B1 | PASS | 200쌍 모두 설계 csv 와 일치 |
| B2 | PASS | 이미지 20장, 최종 평가셋과 겹침 없음 |
| B3 | PASS | 이미지 20장 모두 존재 — 장수 근거는 manual.B3 |
| D2 | PASS | 출력 폴더 신규 |
| E1 | PASS | 지문 일치 |
| E2 | PASS | GPU [] 여유 충분, 겹치는 작업 없음 |
| E4 | PASS | attack_cw_vaesel.py 를 실행 중인 프로세스 3개 중 수정 전 버전을 쓰는 것 없음 |
| E3 | PASS | run_cells.py 는 대기 조건을 쓰지 않음. 선후관계는 완료 표식 파일(DONE)로만 건다 |
| E5 | PASS | 칸·이미지 단위 재개(png+json 존재 시 건너뜀), 실패 칸 재시도 2회, 본 실험은 supervise.sh 로 감시 |
| A3* | PASS | 칸 8개 = 2×2×2 완전 요인: vae ∈ {qwen τ_vae .35, flux2 τ_vae .10} × no_face_mask ∈ {False, True} × 신원 ∈ {r50_only, irse_only}, τ_id −.40 공통, w_vae=w_id=1. irse_only = IRSE-101 ImageNet 정규화 → nearest 112(FaceShield 경로) 단독, r50 은 기록만. 마스크는 VAE 잠재에만 작용(신원 항과 무관). |
| A4* | PASS | τ_vae 는 VAE 마다 '쓸 수 있는 지점'(Qwen .10 은 보호본 PSNR 24.9 로 못 씀, FLUX .10 은 PSNR ~43). FNR = fxid256_n6 FI040 과 같은 설정·시드라 재현 대조(L2 상대차 ≤ 5%). IRSE-101 τ_id −.40 의 비용은 미측정(FaceShield ε12 는 같은 장 IRSE-101 cos ≈ −.13~−.15) — viol·PSNR 로 보고하고 viol>0 도 버리지 않는다. |
| B3* | PASS | 20장 = T5 확인 20장(전부 검증셋 val50 안), 순서도 T5 와 같다. 타깃은 정본 csv/clean_celeba.csv 역순 짝(pairs/ 20개 대조 완료). FS12·clean 10모델 자산이 이미 있다. |
| C1* | PASS | 비교 = FaceShield ε12(matrix256 같은 20장, 각자 런의 clean 기준 CIDR). clean 합성 20장 × 10모델은 T5·t5fill256 사본(provenance_copies.tsv). img00000025 의 8칸 보호본은 vmid256_p1 사본(provenance.tsv, json args·시드 대조 후 반입). |
| C2* | PASS | 보호본은 최선해(best-iterate). 제약 미달성(viol>0) 칸도 보고한다. |
| C3* | PASS | 답하는 질문: 세 요인 각각 어느 수준이 FaceShield ε12 대비 표 1~4·인식률에서 이기는가(N=20). 답하지 않는 것: 테스트셋(test200) 성능 — 채택 뒤 별도. |
| D1* | PASS | 스왑 10모델: DiT 4(Blackwell run_cidr_cells, 빈 메모리 게이트 + 다른 체인이 Blackwell 을 기다리면 양보) + GAN·Diff 6(로컬 1쌍 실행, 빈 메모리 ≥12000MiB 면 남의 작업과 겹쳐도 실행 — 11-17 사용자 지시). |
| F1* | PASS | 20장·256·CelebA-HQ 검증셋(val50). 테스트셋 결론 아님. |
| F2* | PASS | τ_vae 가 VAE 마다 달라 'VAE 효과'는 각자 쓸 수 있는 지점끼리의 비교다(같은 세기 비교 아님). 판정 = 모델별 CIDR 로 FS12 를 이긴 수 + 평균, 단 표 1 PSNR·SSIM 이 FS12 이상일 때만 승. |
| E* | PASS | /data2 여유 1016GB |

`*` = 판단 항목 (근거가 적혀 있는지만 자동 확인)

**판정: 통과**
