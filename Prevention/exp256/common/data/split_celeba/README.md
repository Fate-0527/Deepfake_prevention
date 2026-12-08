# CelebA-HQ 검증 / 테스트 분할 (2026-11-15 확정)

생성: `exp256/tools/build_split_celeba.py` · 점검 결과: `checks.json`

## 정의
- **검증셋 `val/` (50쌍)** — τ 실험(combo_grid, confirm20, T5, τ 격자)에 쓴 50쌍.
  원 목록 `exp256/val/ids50.txt`, `val/pairs50.csv`. 정본 200쌍(`csv/clean_celeba.csv`)의 앞 50쌍(k=0~49).
- **테스트셋 `test/` (200쌍)** — 검증셋을 제외하고, 검증셋과 같은 신원이 없도록 고른 200쌍.
  - 정본 200쌍 − 검증 50쌍 = 150쌍(`val/ids_test150.txt`)
  - − 같은 인물 2쌍(`val/eval_drop.tsv`): img00000206(= img00000061, cos 0.978), img00000171(= 검증 img00000012, cos 0.363)
  - + 보충 52쌍(`csv/pairs_extra_celeba.csv`, 소스 img00000229~295 ↔ 타깃 img00029785~729, `build_eval_extra.py build`)
  - 결함 교체 1쌍: img00000070 ↔ img00029927 (소스 얼굴 아래 절반이 회색 — CelebA-HQ 원본 결함)을
    같은 규칙의 다음 쌍 **img00000296 ↔ img00029728** 로 같은 자리(k=16)에서 교체

## 선정 규칙 (정본·보충 공통)
- 원본 풀 `/data2/FaceDataset/CelebA_HQ/1024/*.jpeg`, 신원 레이블 `CelebA-HQ-to-CelebA-mapping.txt` + `identity_CelebA.txt`
- 소스는 앞 번호부터 오름차순, 타깃은 뒤 번호부터 내림차순, k번째끼리 짝
- antelopev2 det_size 320 으로 얼굴 ≥1개, 가장 큰 얼굴 추정 나이 ≥ 18
- 신원 레이블 고유(타깃은 소스 신원과도 배타). 보충분부터 얼굴 임베딩 cos ≥ 0.35 도 같은 인물로 보고 제외
- 육안 제외 5장: img00000057, img00000080, img00029964, img00029839, img00029823
- 256 은 PIL bilinear

## 점검 (checks.json)
- 500 슬롯 신원 레이블 전부 고유
- 얼굴 임베딩 최대 cos: 검증↔테스트 0.331, 테스트 내부 0.337 (같은 인물 기준 0.35 미만, 걸린 쌍 0)
- 회색 결함: 테스트 최대 img00000056 7.2%(턱 아래 구석, 얼굴 온전 — 유지)

## 파일
```
val/  source/*.png(50) target/*.png(50) pairs.csv manifest.csv ids.txt
test/ source/*.png(200) target/*.png(200) pairs.csv manifest.csv ids.txt
```
파이프라인용(경로가 src256/tgt256 을 가리킴): `exp256/csv/clean_celeba_val50.csv`, `exp256/csv/clean_celeba_test200.csv`
manifest 열: k, role, id, orig_path(1024 원본), identity, age, det_score, origin(정본/보충/교체)

참고: bounded CW(Ours CW-8/12)의 τ 는 별도 파일럿 20쌍(`exp256/pilot/`, 정본·테스트와 신원 분리)으로 골랐다.
