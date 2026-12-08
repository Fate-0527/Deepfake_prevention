# 체크리스트 — irs256_p1 [main]  2026-11-17 02:19:56

- 목적: 우리 δ 는 고주파(주기≤4px 52%)라 PSNR 이 FS12 와 같아도 SSIM .908 < .960 이고 육안 고리 무늬가 보인다. FS 와 같은 저주파 필터로 표 1 을 따라잡는지, FS 인코더로 SimSwap·DiffFace 를 뒤집는지 본다.
- 질문: 저주파 매개화로 SSIM·LPIPS·육안 무늬가 FS12 수준이 되는가(τ_vae .35 도달·PSNR 비용 포함), IRSE-101 단독 τ_id −.15 로 SimSwap·DiffFace 가 FS12 를 넘는가, 두 효과가 겹치는가.

## 설정표

| 칸 | eps | eot_min | steps | bsearch | c_init | lr | es_patience | es_tol | log_steps | r50_only | w_vae | w_id | eot_k | seed | tau_vae | tau_id | lowpass | intent | irse_only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IRS_IM015 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | False | 1.0 | 1.0 | 4 | 17730 | 0.35 | -0.15 | none | {'why': '신원 항을 FaceShield 와 같은 IRSE-101(b336459a, ImageNet 정규화 → nearest 112) 단독으로. τ_id −.15 = FS12 의 같은 장 IRSE-101 cos(−.13 FS100 경로 / −.15 FS50 경로). SimSwap·DiffFace 가 뒤집히는지.'} | True |
| IRS_IM030 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | False | 1.0 | 1.0 | 4 | 17730 | 0.35 | -0.3 | none | {'why': '같은 인코더로 더 깊게(−.30). 우리 s_i 는 EOT 4뷰 평균이라 FS 의 단일 경로 값보다 덜 듣을 수 있다 — 용량 반응.'} | True |

이미지 1장: img00000025

## 점검 결과

| 항목 | 결과 | 내용 |
|---|---|---|
| A1 | PASS | 모든 설정 키가 공격 스크립트의 인자로 존재 |
| A1 | PASS | 비교대상(t5_v035i005 — 같은 하이퍼·시드 규약(img00000025 seed 17730). r50_only 는 IRSE 칸에서 의도적으로 다름)과 11개 값 일치 |
| A2 | PASS | 조기 종료 켜짐 (patience=8) |
| A3 | PASS | 모든 칸에서 항의 켜짐/꺼짐이 가중치와 일치 |
| A5 | PASS | seed=17730 |
| B1 | PASS | 200쌍 모두 설계 csv 와 일치 |
| B2 | PASS | 이미지 1장, 최종 평가셋과 겹침 없음 |
| B3 | PASS | 이미지 1장 모두 존재 — 장수 근거는 manual.B3 |
| D2 | PASS | 출력 폴더 신규 |
| E1 | PASS | 지문 일치 |
| E2 | PASS | GPU [] 여유 충분, 겹치는 작업 없음 |
| E4 | PASS | attack_cw_lowpass.py 를 실행 중인 프로세스 0개 중 수정 전 버전을 쓰는 것 없음 |
| E3 | PASS | run_cells.py 는 대기 조건을 쓰지 않음. 선후관계는 완료 표식 파일(DONE)로만 건다 |
| E5 | PASS | 칸·이미지 단위 재개(png+json 존재 시 건너뜀), 실패 칸 재시도 2회, 본 실험은 supervise.sh 로 감시 |
| A3* | PASS | 두 칸 모두 w_vae=w_id=1, 얼굴 마스크, irse_only(IRSE-101 ImageNet 정규화 → nearest 112 = FaceShield 100 경로; r50 은 기록만), lowpass none(원본과 같은 계산). τ_vae .35, τ_id 만 다름. |
| A4* | PASS | IRSE-101 의 τ_id 비용은 미측정(r50 은 0.1당 ~0.3dB). viol·PSNR 로 보고 viol>0 도 버리지 않는다. |
| B3* | PASS | img00000025 ↔ 타깃 img00029973 (정본 역순 짝, decoy256_p1 pairs 사본). |
| C1* | PASS | 비교 = T5 V035_I005 img00000025(r50 × .35/.05), FaceShield ε12(matrix256 같은 장), odeep256_p1 4칸(r50 τ 심화, 참고). clean 합성은 odeep256_p1 사본(=T5·t5fill 사본) → 모든 칸이 같은 clean 공유. |
| C2* | PASS | 보호본은 최선해(best-iterate). 제약 미달성(viol>0) 장도 보고한다. |
| C3* | PASS | 답하는 질문: 신원 항을 FaceShield 와 같은 IRSE-101 로 바꾸면 FS12 대비 진 칸(SimSwap·DiffFace·UniFace·VGG)이 뒤집히는가, 대신 DiT·Klein 에서 잃는 것은(1장, 후보만). 답하지 않는 것: 채택(20장 확인 필요), 표 1 화질. |
| D1* | PASS | 스왑 10모델: DiT 4(Blackwell run_cidr_cells) + GAN·Diff 6(로컬, 사용자 11-17 지시로 남의 작업과 겹쳐도 실행 — 빈 메모리 ≥12000MiB 만 확인). |
| F1* | PASS | 1장·256·CelebA-HQ 검증셋(val50). 파일럿이라 후보만 낸다. |
| F2* | PASS | bsearch 10. 무계 C&W 라 예산 정합 비교 아님. 가시성은 사용자 육안으로 정한다. |
| E* | PASS | /data2 여유 1016GB |

`*` = 판단 항목 (근거가 적혀 있는지만 자동 확인)

**판정: 통과**
