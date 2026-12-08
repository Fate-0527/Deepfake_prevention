# 체크리스트 — fluxvae256_v035i005 [main]  2026-11-15 15:51:54

- 목적: VAE 항의 인코더를 Qwen VAE 에서 FLUX.2 VAE(klein9b 가 쓰는 인코더)로 바꿔 1장 × 8모델로 본다. nomask256_v035i005(Qwen VAE × 마스크 유무)와 같은 이미지·시드·τ 라 인코더만 다른 비교가 된다.
- 질문: FLUX.2 VAE 를 교란하면 klein9b(화이트박스)·qwen2511(전이)·GAN·Diff 의 보호본 합성이 눈에 달라지는가. 마스크 유무에 따라 어떤가.

## 설정표

| 칸 | eps | eot_min | steps | bsearch | c_init | lr | es_patience | es_tol | log_steps | r50_only | w_vae | w_id | eot_k | seed | tau_vae | tau_id | vae | no_face_mask | intent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F_M_V035_I005 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 17730 | 0.35 | 0.05 | flux2 | False | {'why': "사용자 지시(11-15) 'qwen encoder 가 아니라 flux vae encoder 를 교란하는 방법도'. VAE 항을 FLUX.2 VAE(klein 4B·9B 공통) 얼굴영역 잠재 cos 에. nomask256 의 M(Qwen VAE·마스크)과 인코더만 다르다."} |
| F_N_V035_I005 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 17730 | 0.35 | 0.05 | flux2 | True | {'why': '같은 FLUX.2 VAE, 마스크 해제(잠재 전체 cos). nomask256 의 N(Qwen VAE·마스크 해제)과 인코더만 다르다.'} |

이미지 1장: img00000025

## 점검 결과

| 항목 | 결과 | 내용 |
|---|---|---|
| A1 | PASS | 모든 설정 키가 공격 스크립트의 인자로 존재 |
| A1 | PASS | 비교대상(tau_lo256 — 같은 하이퍼·같은 1장·같은 시드(인코더만 다름))과 13개 값 일치 |
| A2 | PASS | 조기 종료 켜짐 (patience=8) |
| A3 | PASS | 모든 칸에서 항의 켜짐/꺼짐이 가중치와 일치 |
| A5 | PASS | seed=17730 |
| B1 | PASS | 200쌍 모두 설계 csv 와 일치 |
| B2 | PASS | 이미지 1장, 최종 평가셋과 겹침 없음 |
| B3 | PASS | 이미지 1장 모두 존재 — 장수 근거는 manual.B3 |
| D2 | PASS | 출력 폴더 신규 |
| E1 | PASS | 지문 일치 |
| E2 | PASS | GPU [] 여유 충분, 겹치는 작업 없음 |
| E4 | PASS | attack_cw_vaesel.py 를 실행 중인 프로세스 2개 중 수정 전 버전을 쓰는 것 없음 |
| E3 | PASS | run_cells.py 는 대기 조건을 쓰지 않음. 선후관계는 완료 표식 파일(DONE)로만 건다 |
| E5 | PASS | 칸·이미지 단위 재개(png+json 존재 시 건너뜀), 실패 칸 재시도 2회, 본 실험은 supervise.sh 로 감시 |
| A3* | PASS | 두 칸 모두 w_vae = w_id = 1, τ 0.35/0.05, vae=flux2 이고 no_face_mask 만 다르다. 두 항 모두 켜짐. |
| A4* | PASS | FLUX.2 VAE 0.35 도달성: 스모크(60스텝, c=1000, bsearch 1)에서 얼굴영역 cos 0.938→0.253, viol 0. viol 은 그대로 보고. |
| B3* | PASS | 타깃은 정본 csv/clean_celeba.csv 역순 짝(img00000025 → img00029973). 정렬 zip 금지. |
| C1* | PASS | nomask256 의 M/N 과 인코더만 다르다(같은 이미지·시드·τ·하이퍼·타깃). τ_vae 0.35 는 인코더마다 다른 공간의 cos 라 같은 '세기'가 아니다 — 0줄(PSNR)을 같이 본다. |
| C2* | PASS | 보호본은 최선해(best-iterate). viol>0 도 보고. |
| C3* | PASS | 답하는 질문: FLUX.2 VAE 교란이 육안 교란을 만드는가(1장, 후보만). 답하지 않는 것: 채택(20장 확인 필요), 예산 정합 비교. |
| D1* | PASS | 스왑 8모델: klein9b·qwen2511(DiT, run_cidr_cells, Blackwell), SimSwap·BlendSwap·UniFace(GAN), InstantID·DiffSwap·DiffFace(Diff). GAN·Diff 는 T5 와 같은 1쌍 실행. clean 도 이 런에서 다시 만들어 (4)·(5) 가 같은 엔진. |
| F1* | PASS | 1장·256·CelebA-HQ(검증셋 50쌍 안). 파일럿이라 후보만 낸다. |
| F2* | PASS | bsearch 10. 무계 C&W 라 예산 정합 비교 아님. 가시성은 사용자 육안으로 정한다. |
| E* | PASS | /data2 여유 1017GB |

`*` = 판단 항목 (근거가 적혀 있는지만 자동 확인)

**판정: 통과**
