# 체크리스트 — fxvo256_n6 [main]  2026-11-16 15:24:51

- 목적: FX010(FLUX VAE τ.10 + r50 τ_id .05)은 klein 신원을 무너뜨렸지만 보호본 윤곽선에 노이즈가 보인다(사용자). 신원 항을 끄면 노이즈가 사라지는지, klein 붕괴는 남는지 본다.
- 질문: 신원 항 없이 FLUX.2 VAE 전체 잠재 cos ≤ 0.10 만으로 klein9b·klein4b 보호본 합성의 신원이 무너지는가, 보호본 화질·윤곽선 노이즈는 FX010 대비 어떤가.

## 설정표

| 칸 | eps | eot_min | steps | bsearch | c_init | lr | es_patience | es_tol | log_steps | r50_only | w_vae | w_id | eot_k | seed | tau_vae | tau_id | vae | no_face_mask | intent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FV010 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 0.0 | 4 | 17730 | 0.1 | 0.05 | flux2 | True | {'id': 'off', 'why': "사용자 지시(11-16) 'τ_id 도 0.05 처럼 낮지 않아도 교란되나 — 끄고 해보자'. FX010 에서 신원 항만 끈다(τ_id 값은 w_id 0 이라 무효). 보호본의 윤곽선 노이즈가 신원 항 몫인지, klein 신원 붕괴가 VAE 항만으로 나오는지 가른다."} |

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
| E4 | PASS | attack_cw_vaesel.py 를 실행 중인 프로세스 3개 중 수정 전 버전을 쓰는 것 없음 |
| E3 | PASS | run_cells.py 는 대기 조건을 쓰지 않음. 선후관계는 완료 표식 파일(DONE)로만 건다 |
| E5 | PASS | 칸·이미지 단위 재개(png+json 존재 시 건너뜀), 실패 칸 재시도 2회, 본 실험은 supervise.sh 로 감시 |
| A3* | PASS | 칸 1개: vae=flux2·no_face_mask·w_vae=1·w_id=0(신원 항 끔)·τ_vae 0.10. FX010 과 w_id 만 다르다. |
| A4* | PASS | FLUX 잠재는 FX010 에서 τ .10 을 c 3.9~31 로 도달(viol 0). 신원 항이 없으면 c 가 더 작을 것. 도달 여부는 viol 로 보고. |
| B3* | PASS | 6장 = fxlad256_n6 와 같은 장(img00000025·10·39·06·38·17), 같은 순서. 타깃은 정본 역순 짝. |
| C1* | PASS | 비교 대상 = fxlad256_n6 FX010(같은 장·시드·하이퍼, 신원 항 r50 τ_id .05 켜짐). clean 합성은 이 런에서 같은 엔진으로 다시 만든다. |
| C2* | PASS | 보호본은 최선해(best-iterate). viol>0 도 보고. |
| C3* | PASS | 답하는 질문: 보호본 노이즈가 신원 항 몫인가, klein 붕괴가 VAE 항만으로 나오는가(6장, 후보만). 답하지 않는 것: GAN·Diff·Qwen(신원 항이 없으면 FLUX 공격은 이들에 전이 0 — fluxvae256 측정). |
| D1* | PASS | 스왑: klein9b·klein4b(DiT, run_cidr_cells, Blackwell, clean 포함). 나머지 모델은 돌리지 않는다. |
| F1* | PASS | 6장·256·CelebA-HQ 검증셋. 파일럿이라 후보만 낸다. |
| F2* | PASS | bsearch 10. 무계 C&W 라 예산 정합 비교 아님. 가시성은 사용자 육안으로 정한다. |
| E* | PASS | /data2 여유 1017GB |

`*` = 판단 항목 (근거가 적혀 있는지만 자동 확인)

**판정: 통과**
