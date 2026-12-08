# 체크리스트 — qxlad256_n6 [main]  2026-11-16 15:06:23

- 목적: FLUX.2 VAE 잠재 cos 를 0.10 까지 밀자 klein 이 소스를 버리고 타깃 얼굴을 그렸다(fxlad256_n6 FX010, 6장 중 5장 IR-SE50 비인식). 같은 깊이(잠재 전체 cos 0.10)를 Qwen VAE 에 걸면 Qwen 2509·2511 출력에서도 같은 신원 붕괴가 나오는지, 그때 보호본 화질은 얼마인지 본다.
- 질문: Qwen VAE 전체 잠재 cos ≤ 0.10 에서 qwen2509·qwen2511 보호본 합성의 신원이 무너지는가(ISM·FR·육안), 보호본 PSNR·SSIM 은 얼마인가.

## 설정표

| 칸 | eps | eot_min | steps | bsearch | c_init | lr | es_patience | es_tol | log_steps | r50_only | w_vae | w_id | eot_k | seed | tau_vae | tau_id | vae | no_face_mask | intent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QX010 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 17730 | 0.1 | 0.05 | qwen | True | {'why': "사용자 질문(11-16) 'qwen vae 를 0.1 까지 낮췄을 때 유의미해지는지' — FLUX VAE τ0.10(FX010)이 klein 신원을 무너뜨린 것과 같은 일이 Qwen 에서도 일어나는가. FX010 과 같은 6장·시드·하이퍼, VAE 만 Qwen."} |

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
| A3* | PASS | 칸 1개: vae=qwen·no_face_mask·w_vae=w_id=1·τ_vae 0.10·τ_id 0.05. FX010 과 vae 만 다르다. |
| A4* | PASS | Qwen 전체 잠재는 nomask256 에서 τ .35 에 c≈336·PSNR 34.9. 0.10 은 c 가 더 커야 하므로 c_init 1000 에서 못 잡으면 bsearch 가 ×10 상향. 도달 여부는 viol 로 보고. |
| B3* | PASS | 6장 = fxlad256_n6 와 같은 장(img00000025·10·39·06·38·17), 같은 순서. 타깃은 정본 역순 짝. |
| C1* | PASS | 비교 대상 = fxlad256_n6 FX010(같은 장·시드·하이퍼, FLUX.2 VAE). clean 합성은 이 런에서 같은 엔진으로 다시 만든다. |
| C2* | PASS | 보호본은 최선해(best-iterate). viol>0 도 보고. |
| C3* | PASS | 답하는 질문: Qwen VAE 를 같은 깊이로 밀면 Qwen 출력 신원이 무너지는가, 화질 비용은 얼마인가(6장, 후보만). 답하지 않는 것: 벤치마크 채택(화질 조건 별도), GAN·Diff(신원 항은 FX010 과 같아 생략). |
| D1* | PASS | 스왑: qwen2511·qwen2509·klein9b·klein4b(DiT, run_cidr_cells, Blackwell, clean 포함). GAN·Diff 는 돌리지 않는다. |
| F1* | PASS | 6장·256·CelebA-HQ 검증셋. 파일럿이라 후보만 낸다. |
| F2* | PASS | bsearch 10. 무계 C&W 라 예산 정합 비교 아님. 가시성은 사용자 육안으로 정한다. |
| E* | PASS | /data2 여유 1017GB |

`*` = 판단 항목 (근거가 적혀 있는지만 자동 확인)

**판정: 통과**
