# 체크리스트 — fxlad256_n6 [main]  2026-11-15 17:02:17

- 목적: fluxvae256 1장 파일럿에서 FLUX.2 VAE·마스크 해제(τ .35/.05)가 PSNR 46.6 으로 klein9b 출력에 흰 줄을 냈다(사용자 육안 확인). τ_vae 를 0.20·0.10 으로 낮춰 흰 줄이 진해지는지, 다른 5장에서도 같은 무늬가 나오는지 본다.
- 질문: FLUX.2 VAE 전체 잠재 cos 를 0.35→0.20→0.10 으로 내리면 klein9b·klein4b 보호본 합성의 흰 무늬가 6장 모두에서 나타나는가, 보호본은 비가시로 남는가.

## 설정표

| 칸 | eps | eot_min | steps | bsearch | c_init | lr | es_patience | es_tol | log_steps | r50_only | w_vae | w_id | eot_k | seed | tau_vae | tau_id | vae | no_face_mask | intent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FX035 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 17730 | 0.35 | 0.05 | flux2 | True | {'why': 'fluxvae256 F_N 과 같은 설정(사용자가 klein9b 흰 줄을 확인한 칸). img00000025 는 그 결과 사본(같은 시드 17730), 나머지 5장에서 재현 여부.'} |
| FX020 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 17730 | 0.2 | 0.05 | flux2 | True | {'why': "사용자 지시(11-15) 'tau 값을 더 낮춰서'. FX035 가 PSNR 46.6 이라 예산 여유가 크다."} |
| FX010 | 8.0 | 0.25 | 800 | 10 | 1000 | 0.003 | 8 | 0.005 | 0 | True | 1.0 | 1.0 | 4 | 17730 | 0.1 | 0.05 | flux2 | True | {'why': '더 깊은 칸. 흰 줄이 진해지는지와 보호본 비가시성(PSNR·LPIPS)이 어디까지 유지되는지.'} |

이미지 6장: img00000025 img00000010 img00000039 img00000006 img00000038 img00000017

## 점검 결과

| 항목 | 결과 | 내용 |
|---|---|---|
| A1 | PASS | 모든 설정 키가 공격 스크립트의 인자로 존재 |
| A1 | **FAIL** | 불일치: 이미지 목록이 비교대상과 다름 (/data2/deepfake/exp256/runs/tau_lo256/ids_main.txt) |
| A2 | PASS | 조기 종료 켜짐 (patience=8) |
| A3 | PASS | 모든 칸에서 항의 켜짐/꺼짐이 가중치와 일치 |
| A5 | PASS | seed=17730 |
| B1 | PASS | 200쌍 모두 설계 csv 와 일치 |
| B2 | PASS | 이미지 6장, 최종 평가셋과 겹침 없음 |
| B3 | PASS | 이미지 6장 모두 존재 — 장수 근거는 manual.B3 |
| D2 | PASS | 기존 결과가 있는 칸 ['FX035'] — 재개 모드로 이어 돈다(덮어쓰지 않음, png+json 있으면 건너뜀) |
| E1 | PASS | 지문 일치 |
| E2 | PASS | GPU [] 여유 충분, 겹치는 작업 없음 |
| E4 | PASS | attack_cw_vaesel.py 를 실행 중인 프로세스 2개 중 수정 전 버전을 쓰는 것 없음 |
| E3 | PASS | run_cells.py 는 대기 조건을 쓰지 않음. 선후관계는 완료 표식 파일(DONE)로만 건다 |
| E5 | PASS | 칸·이미지 단위 재개(png+json 존재 시 건너뜀), 실패 칸 재시도 2회, 본 실험은 supervise.sh 로 감시 |
| A3* | PASS | 세 칸 모두 vae=flux2·no_face_mask·w_vae=w_id=1·τ_id 0.05 이고 τ_vae 만 다르다. |
| A4* | PASS | FX035 는 fluxvae256 에서 c 9.8·viol 0 으로 쉽게 도달. 0.20·0.10 도달 여부는 viol 로 보고. |
| B3* | PASS | 6장 = img00000025(기존 파일럿) + confirm20 중 klein9b·qwen2511 원본 합성이 유효(IR-SE50 ≥ .322·ArcFace ≥ .238, T5 표준 엔진)한 장에서 성별·나이·피부·배경이 겹치지 않게 고른 5장(10·39·06·38·17). 타깃은 정본 역순 짝. |
| C1* | PASS | 칸 사이에는 τ_vae 만 다르다. Qwen VAE 칸과의 비교는 nomask256·fluxvae256 (img00000025 만). |
| C2* | PASS | 보호본은 최선해(best-iterate). viol>0 도 보고. |
| C3* | PASS | 답하는 질문: 흰 무늬가 다른 장에서도 나오는가, τ 를 낮추면 진해지는가(6장, 후보만). 답하지 않는 것: 채택(20장), Qwen 계열 방어(이 손실은 Qwen VAE 를 안 건드린다). |
| D1* | PASS | 스왑: klein9b·klein4b·qwen2511(DiT, run_cidr_cells, Blackwell) + SimSwap·BlendSwap·UniFace·InstantID·DiffSwap·DiffFace(로컬 1쌍 실행). clean 도 이 런에서 다시 만든다. |
| F1* | PASS | 6장·256·CelebA-HQ 검증셋. 파일럿이라 후보만 낸다. |
| F2* | PASS | bsearch 10. 무계 C&W 라 예산 정합 비교 아님. 가시성은 사용자 육안으로 정한다. |
| E* | PASS | /data2 여유 1017GB |

`*` = 판단 항목 (근거가 적혀 있는지만 자동 확인)

**판정: 불통과 (1건)**
