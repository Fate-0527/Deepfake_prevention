# 비교2 — ID-임베딩 공격 vs VAE 공격 (같은 Qwen+BFS face-swap) — 최종

**완료본 (arcface n=200, 매칭 head-to-head n=199).** 계산 2026-07-27.

## 셋업
- 무대: **Qwen-Image-Edit-2511 + BFS**, CelebA-HQ, 1024. 동일 소스로 매칭 비교.
- **ArcFace 공격(baseline)** = 순수 신원임베딩 공격(NullSwap/Anti-Forgery 패러다임): `max 1-cos(ArcFace(x_adv),ArcFace(x))`, whole-image Linf=16/255 (달성 D_id≈1.86, ArcFace cos를 -0.86까지 밀어냄 = 극단적).
- **우리(VAE)** = 얼굴영역 VAE latent CW-L2, **τ=0.10** (본 실험 운영값).

## Head-to-head (같은 199 소스)
| 지표 | ArcFace(ID) | **우리 τ0.10(VAE)** | 좋은 방향 |
|---|---|---|---|
| PSNR | 29.18 | **32.01** | ↑ (우리) |
| SSIM | 0.616 | **0.814** | ↑ (우리) |
| LPIPS(x·x_adv) | **0.258** | 0.306 | ↓ (arcface 근소 우위) |
| ISM_clean | 0.605 | 0.605 | (동일 baseline) |
| ISM_prot | 0.544 | **0.197** | ↓ (우리 압도) |
| **CIDR** | 0.181 | **0.513** | ↑ (우리 ~3배) |
| 보호율(ISM<0.30) | **10.5%** | **76.9%** | ↑ (우리 ~7배) |

## ArcFace baseline 전체 집계 (n=200)
- ISM_clean 0.605 → ISM_prot **0.544** (거의 안 떨어짐, Δ0.06)
- CIDR **0.180**, 보호율 **10.5% (21/200)**, 유효셋 CIDR 0.192
- 즉 **ArcFace cos를 -0.86까지 극단적으로 밀어도 Qwen 출력 신원은 거의 그대로** → 방어 실패.

## 해석
1. **ID-임베딩 공격은 Qwen에서 무력** (보호율 10.5%, CIDR 0.18). Qwen이 ArcFace를 안 쓰고 VAE로 신원을 읽기 때문 = 패러다임 불일치.
2. **우리 VAE 공격은 강력** (보호율 77%, CIDR 0.51). 공격 대상(VAE)이 Qwen의 실제 신원 경로.
3. **은닉성도 PSNR/SSIM은 우리 우위** (32/0.81 vs 29/0.62). LPIPS만 근소하게 arcface(0.26 vs 0.31) — 우리 τ0.10이 얼굴영역에 강한 섭동을 집중해 지각거리가 조금 큼. @256 프로토콜에선 우리 ~37.5/0.95로 격차 더 유리.

## 정직한 caveat
- 이 arcface baseline은 **whole-image Linf16 crude 버전**이라 논문 NullSwap/Anti-Forgery(모델기반, 256 SimSwap PSNR 30~39/SSIM 0.95)보다 은닉성이 낮음 — 은닉성 절대비교는 그 논문값과 직접 매칭 어려움.
- 단 **핵심 주장(ID 공격이 Qwen 신원을 못 막음, 보호율 10.5% vs 77%)은 견고** — baseline이 ArcFace를 극단까지 밀었는데도 실패했으므로.

## 원본
- `results/celebahq_arcface_{pixel,ident}.csv`, `results/celebahq_arcface_report.txt`
- 우리 τ0.10: `results/celebahq_t010_{pixel,ident}.csv`
