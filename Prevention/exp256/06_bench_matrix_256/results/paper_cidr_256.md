```
256 · 정본 200장 — ISM / CIDR (ICML 2026 Baek et al. 정의 그대로)
====================================================================================================
세트: csv/clean_celeba.csv (CelebA-HQ 앞200 ↔ 뒤200 역순 1:1), n=200, 필터 없음
CIDR = mean_i max(0, 1 − L_ID(x,G(x)) / L_ID(x,G(x_adv)))   L_ID = 1 − cos
ISM  = mean_i cos(x, G(x_adv))                                 낮을수록 방어 성공
주 인코더: IR-SE50 고정크롭 — pdbench evaluate_id.py 의 load_image_as_tensor·compute_id_loss 직접 호출
          체크포인트 /data2/deepfake/DeepFake_Prevention/Prevention/REFace/Other_dependencies/arcface/model_ir_se50.pth (md5 ccee24aae1d3)
교차검증: ArcFace antelopev2 (det 320, thresh 0.05) — 같은 장별 식
환경: torch 2.5.1+cu121 · insightface 1.0.1 · onnxruntime 1.23.2 · comfy env
모델 평균 열 = 모든 기법이 200장을 갖춘 모델만: simswap, qwen2509, qwen2511, klein4b, klein9b
  · blendswap: clean 미완 0/200
  · instantid: clean 미완 0/200

## 보호본 품질 (원본 소스 ↔ 보호본)
  기법                     PSNR↑   L∞↓
  DF-RAP                 36.54     6
  FaceShield ε=8         37.05     8
  FaceShield ε=12        36.50    12
  Initiative             34.36     6
  Anti-Forgery           44.77    69
  Ours CW-8 (200st)      36.62     8
  Ours CW-8 (800st)      38.38     8
  Ours CW-12 (800st)     38.97    12

## CIDR ↑  [주 지표 · IR-SE50 · 논문 정의]
  기법                     L∞    simswap  blendswap  instantid   qwen2509   qwen2511    klein4b    klein9b       평균
  DF-RAP                  6     0.3935          —          —     0.1181     0.0753     0.0333     0.0966   0.1433
  FaceShield ε=8          8     0.4224          —          —     0.2453     0.2516     0.0665     0.2577   0.2487
  FaceShield ε=12        12     0.4570          —          —     0.2824     0.2842     0.0762     0.2900   0.2780
  Initiative              6     0.0243          —          —     0.2074     0.1587     0.0657     0.2775   0.1467
  Anti-Forgery           69     0.1182          —          —     0.0413     0.0474     0.0055     0.0111   0.0447
  Ours CW-8 (200st)       8     0.1813          —          —     0.2790     0.2771     0.0886     0.3209   0.2294
  Ours CW-8 (800st)       8     0.2112          —          —     0.2981     0.3067     0.1031     0.3329   0.2504
  Ours CW-12 (800st)     12     0.2228          —          —     0.3191     0.3248     0.1068     0.3406   0.2628

## ISM ↓  [IR-SE50]
  기법                     L∞    simswap  blendswap  instantid   qwen2509   qwen2511    klein4b    klein9b       평균
  (clean, 보호 없음)                0.5690          —          —     0.6171     0.6423     0.3321     0.6055   0.5532
  DF-RAP                  6     0.2813          —          —     0.6046     0.6470     0.3134     0.5709   0.4835
  FaceShield ε=8          8     0.2463          —          —     0.5171     0.5405     0.2914     0.5022   0.4195
  FaceShield ε=12        12     0.1980          —          —     0.4922     0.5169     0.2841     0.4804   0.3943
  Initiative              6     0.5615          —          —     0.5428     0.5905     0.2912     0.4836   0.4939
  Anti-Forgery           69     0.5118          —          —     0.6363     0.6473     0.3312     0.6053   0.5464
  Ours CW-8 (200st)       8     0.4743          —          —     0.4961     0.5262     0.2751     0.4577   0.4459
  Ours CW-8 (800st)       8     0.4545          —          —     0.4812     0.5050     0.2632     0.4484   0.4305
  Ours CW-12 (800st)     12     0.4458          —          —     0.4650     0.4913     0.2599     0.4421   0.4208

## CIDR ↑  [교차검증 · ArcFace antelopev2]
  기법                     L∞    simswap  blendswap  instantid   qwen2509   qwen2511    klein4b    klein9b       평균
  DF-RAP                  6     0.3624          —          —     0.1392     0.0998     0.0387     0.1083   0.1497
  FaceShield ε=8          8     0.3926          —          —     0.2587     0.2800     0.0660     0.2475   0.2490
  FaceShield ε=12        12     0.4143          —          —     0.2857     0.3112     0.0733     0.2673   0.2704
  Initiative              6     0.0314          —          —     0.2521     0.2088     0.0685     0.2862   0.1694
  Anti-Forgery           69     0.1245          —          —     0.0550     0.0487     0.0077     0.0130   0.0498
  Ours CW-8 (200st)       8     0.2489          —          —     0.4336     0.5079     0.1603     0.4266   0.3555
  Ours CW-8 (800st)       8     0.2803          —          —     0.4543     0.5302     0.1711     0.4442   0.3760
  Ours CW-12 (800st)     12     0.2942          —          —     0.4596     0.5399     0.1740     0.4464   0.3828

## ISM ↓  [교차검증 · ArcFace antelopev2]
  기법                     L∞    simswap  blendswap  instantid   qwen2509   qwen2511    klein4b    klein9b       평균
  (clean, 보호 없음)                0.4705          —          —     0.5787     0.6375     0.2593     0.5427   0.4977
  DF-RAP                  6     0.1687          —          —     0.5565     0.6384     0.2335     0.4964   0.4187
  FaceShield ε=8          8     0.1251          —          —     0.4596     0.5202     0.2139     0.4291   0.3496
  FaceShield ε=12        12     0.0911          —          —     0.4421     0.4935     0.2076     0.4137   0.3296
  Initiative              6     0.4561          —          —     0.4632     0.5610     0.2116     0.3925   0.4169
  Anti-Forgery           69     0.3969          —          —     0.6000     0.6497     0.2578     0.5443   0.4897
  Ours CW-8 (200st)       8     0.2971          —          —     0.2770     0.2835     0.1261     0.2264   0.2420
  Ours CW-8 (800st)       8     0.2666          —          —     0.2455     0.2464     0.1139     0.2024   0.2150
  Ours CW-12 (800st)     12     0.2520          —          —     0.2371     0.2281     0.1106     0.1957   0.2047

ArcFace 검출 실패로 n<200 인 칸: 없음

총 소요 958초
```
