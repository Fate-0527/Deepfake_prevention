# 선정 정성 사례 — klein9b, CelebA (2026-10-29)

비교군 5종(FaceShield e8/e12, Initiative, Anti-Forgery, DF-RAP)의 합성은 Clean 합성과 같고,
Ours(o800e8: bounded CW, eps 8/255, 800스텝, tau_vae 0.71 / tau_id -0.12)만 달라지는 사례.
육안 전수 선별(qwen2509·qwen2511·klein9b 600행) 결과 가장 뚜렷한 2쌍.

- figure_klein9b_0146_0149.png : Source | Protected(Ours) | |delta|x10 | Target | Clean | 비교군5 | Ours
- <pair_id>/01~10_*.png        : 개별 원본 파일 복사본(256px). 원본 위치:
  src256/celeba, prot/celeba/o800e8, tgt256/celeba, swaps/celeba/<cond>/klein9b
- 페어링: csv/clean_celeba.csv (역순 설계). 0146→img00029864, 0149→img00029861
- make_figure.py : 그림 재생성

섭동 위치(n=199): 얼굴 박스 안 평균 |d| 3.80, 밖 0.90 (4.2배). 0146 3.7배, 0149 4.1배.

## 본문용 합성 비교 그림 (2026-10-30 확정)
- `figure_swap_klein9b_0146_0149.png`: Source | Target | Clean | 비교군 5종 | Ours (2행, 셀 256px). `make_swap_figure.py` 로 생성.
- 0011·0114 는 차이가 약해 제외했다. 보호본 비가시성은 `prot_select/figure_source_vs_protected.png`(0116·0225)가 맡는다.
