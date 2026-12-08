# main_exp — 8~9월 본 실험 설계 기록

서버 `/data2/deepfake/main_exp` 의 문서·메타데이터만 옮겼다(이미지·보호본·스왑 결과는 제외).

| 파일 | 내용 |
|---|---|
| `loss_design_record.html` | 손실함수 설계 기록 — ID 항 구성(단일 인코더 → 3인코더 앙상블 G3b)과 λ 비율 결정 과정 |
| `meta/pairs_*.csv`, `meta/pilot_*.csv` | CelebA-HQ·VGGFace2-HQ·FFHQ 소스–타깃 쌍 목록 (`*_bw.csv` 는 원격 서버 경로판) |
| `meta/g4_17.csv`, `meta/m15_17.csv` | 17장 라인업 그리드 입력 목록 |
| `file_pins.txt` | 실행기·가중치 파일 md5 지문 (`../swap_runners/check_pins.sh` 가 대조) |

같은 내용을 슬라이드로 만든 `손실함수_설계_전체.pdf`, `ArcFace_손실항_설계.pdf` 는 실존 인물 사진이 든
그리드가 많아 서버에만 둔다. 절제 결과 수치는 [../MAIN_EXPERIMENT_PLAN.md](../MAIN_EXPERIMENT_PLAN.md) 2절 표에 있다.
