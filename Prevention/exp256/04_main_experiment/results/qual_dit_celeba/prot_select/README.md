# 원본 vs 보호본(o800e8) 비가시성 선별 — CelebA 200장 (2026-10-30)

1) 지표: invisibility_rank.csv — LPIPS↓, PSNR↑, SSIM↑, 피부 |d|↓(국소σ<2, 60<밝기<230) 의 순위 평균.
   200장 평균 LPIPS .0317 / PSNR 38.38 / SSIM .9539, L∞=8 전부.
2) 육안: grid_top01/02(상위 20), grid_reference(0146·0149·최하위), grid_final_picks(최종).
   열 = Source | Protected | 얼굴중앙 2배(nearest) | 2배 | |delta|x10.

최종 판정(2배 확대 기준):
  1순위 img00000116, img00000001, img00000227, img00000225 — 확대해도 거의 구분 불가
  2순위 img00000217, img00000214 — 원래 피부 질감이 있어 가려지지만 확대 시 볼·이마에 잔선
지표 1위 img00000022 는 확대 시 이마·볼 물결무늬가 보여 제외.
selected/ : 위 6쌍의 원본/보호본 PNG.
make_prot_grid.py : 그리드 재생성.
