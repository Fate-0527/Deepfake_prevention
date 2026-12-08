# 체크리스트 — fxid256_n6 [main]  2026-11-16 17:06:50

- 목적: FLUX VAE τ.10 은 klein 신원을 무너뜨리지만 GAN·Diff·Qwen 에는 전이되지 않는다(신원 항 r50 τ_id .05 로는 SimSwap·UniFace·DiffFace 에서 FaceShield ε12 에 짐). 앙상블 없이 r50 신원 항을 음수까지 밀면 GAN·Diff 교란(지표)이 FaceShield 를 넘는지 본다.
- 질문: r50 τ_id 를 0.05 → −0.20 → −0.40 으로 내리면 GAN·Diff 6모델의 ISM·CIDR·FR 인식률이 따라 오르는가, 보호본 PSNR·SSIM 비용은 얼마인가.

## 설정표

| 칸 | eps | eot_min | steps | bsearch | c_init | lr | es_patience | es_tol | log_steps | r50_only | w_vae | w_id | eot_k | seed | tau_vae | tau_id | vae | no_face_mask | intent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FI020 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 17730 | 0.1 | -0.2 | flux2 | True | {'why': "사용자 지시(11-16) 'flux vae 로 klein 교란 성공 — id 항으로 gan·diffusion 까지 교란되게', 앙상블은 보류(r50 단독). FX010(τ_id .05) 보다 r50 을 음수까지 민다."} |
| FI040 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 17730 | 0.1 | -0.4 | flux2 | True | {'why': '더 깊은 칸. GAN·Diff CIDR·FR 이 τ_id 를 따라 오르는지, 보호본 화질(윤곽선 노이즈)이 FaceShield ε12 수준(PSNR 36.6·SSIM .959) 위에 남는지.'} |

이미지 6장: img00000025 img00000010 img00000039 img00000006 img00000038 img00000017

## 점검 결과

| 항목 | 결과 | 내용 |
|---|---|---|
| A1 | PASS | 모든 설정 키가 공격 스크립트의 인자로 존재 |
| A1 | PASS | 비교대상(tau_lo256 — 같은 하이퍼·시드 규약(이미지 목록은 의도적으로 6장으로 늘림))과 13개 값 일치 |
| A2 | PASS | 조기 종료 켜짐 (patience=8) |
| A3 | PASS | 모든 칸에서 항의 켜짐/꺼짐이 가중치와 일치 |
| A5 | PASS | seed=17730 |
| B1 | PASS | 200쌍 모두 설계 csv 와 일치 |
| B2 | PASS | 이미지 6장, 최종 평가셋과 겹침 없음 |
| B3 | PASS | 이미지 6장 모두 존재 — 장수 근거는 manual.B3 |
| D2 | PASS | 출력 폴더 신규 |
| E1 | PASS | 지문 일치 |
| E2 | PASS | GPU [] 여유 충분, 겹치는 작업 없음 |
| E4 | PASS | attack_cw_vaesel.py 를 실행 중인 프로세스 0개 중 수정 전 버전을 쓰는 것 없음 |
| E3 | PASS | run_cells.py 는 대기 조건을 쓰지 않음. 선후관계는 완료 표식 파일(DONE)로만 건다 |
| E5 | PASS | 칸·이미지 단위 재개(png+json 존재 시 건너뜀), 실패 칸 재시도 2회, 본 실험은 supervise.sh 로 감시 |
| A3* | PASS | 칸 2개: vae=flux2·no_face_mask·w_vae=w_id=1·r50 단독·τ_vae .10, τ_id −.20/−.40. FX010 과 τ_id 만 다르다. |
| A4* | PASS | FX010 은 τ_id .05 를 c 3.9~31 로 도달. 음수 τ_id 는 c·L2 가 커질 것. 도달 여부는 viol 로 보고. |
| B3* | PASS | 6장 = fxlad256_n6 와 같은 장(img00000025·10·39·06·38·17), 같은 순서. 타깃은 정본 역순 짝. |
| C1* | PASS | 비교 대상 = fxlad256_n6 FX010(τ_id .05), fxvo256_n6 FV010(신원 항 끔), matrix256 fs12(같은 6장). clean 합성은 fxlad256_n6 사본(같은 엔진·같은 짝, provenance_copies.tsv). |
| C2* | PASS | 보호본은 최선해(best-iterate). viol>0 도 보고. |
| C3* | PASS | 답하는 질문: 앙상블 없이 r50 τ_id 만 깊게 해서 GAN·Diff 지표가 FaceShield 를 넘는가, 화질 비용(6장, 후보만). 답하지 않는 것: 채택(20장), Qwen(FLUX VAE 는 Qwen 에 전이 0). |
| D1* | PASS | 스왑: klein9b·klein4b·qwen2511(DiT, run_cidr_cells, Blackwell) + SimSwap·BlendSwap·UniFace·InstantID·DiffSwap·DiffFace(로컬 1쌍 실행). clean 은 fxlad 사본. |
| F1* | PASS | 6장·256·CelebA-HQ 검증셋. 파일럿이라 후보만 낸다. |
| F2* | PASS | bsearch 10. 무계 C&W 라 예산 정합 비교 아님. 가시성은 사용자 육안으로 정한다. |
| E* | PASS | /data2 여유 1016GB |

`*` = 판단 항목 (근거가 적혀 있는지만 자동 확인)

**판정: 통과**
