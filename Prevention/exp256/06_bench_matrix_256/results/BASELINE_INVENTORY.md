# 벤치마크 방어기법 — 256 / 1024 실험 정리  (2026-11-10)

두 해상도에서 **서로 다른 실험**이 돌았다. 표본·모델·기법 구성이 전부 다르므로
한 표에 섞으면 안 된다.

---

## 1. 한눈에

| | **256 실험** | **1024 실험** |
|---|---|---|
| 표본 | 20장 (평가용) / 252장 보유 | 112장 |
| 소스 | `exp256/src256/celeba` | `celeba_study/sources_celebahq` |
| 대상 모델 | DiT 4종 (qwen2509/2511, klein4b/9b) | VAE 4종 동일 + GAN/Diffusion 6종 |
| 비교 기법 | DF-RAP, FaceShield ε8/ε12, Initiative, Anti-Forgery | Initiative, CMUA, Anti-Forgery, DF-RAP, FaceShield |
| Ours | CW τ 사다리 (0.85/0.75 ~ 0.65/0.65) | **구형 G4** (예산 무제약) |
| 결과 파일 | `results/c20all_paper_tables.md` | `results/bench1024_n112.md` |

**가장 큰 차이: Ours 가 서로 다른 기법이다.** 256 은 예산을 맞춘 CW, 1024 는 예산 무제약 G4.

---

## 2. 256 실험

### 자산
```
보호본  exp256/prot/celeba/{dfrap, fs8, fs12, init, anti}      각 252장
        exp256/prot/celeba/{o200e8, o800e8, o800e12}           각 200장 (우리 구 계보)
        exp256/prot/celeba/clean                               200장
스왑    exp256/swaps/celeba/<기법>/{qwen2509, qwen2511, klein4b, klein9b}
```

### 섭동량 (N=4 실측)
```
기법              PSNR↑   SSIM↑   L∞↓     L2↓
DF-RAP           36.51  0.9038     6   0.0150
FaceShield ε=8   37.11  0.9656     8   0.0139
FaceShield ε=12  36.52  0.9616    12   0.0149
Initiative       34.42  0.8754     6   0.0190
Anti-Forgery     44.76  0.9845    11   0.0058
Ours τ0.65/0.65  47.46  0.9888    16   0.0043
```

### CIDR (ArcFace, n=20) — `c20all_paper_tables.md`
```
모델       DF-RAP  FS ε8  FS ε12  Initiative  Anti-F  Ours 0.85/0.75  0.75/0.70  0.70/0.65  0.65/0.65
qwen2509   0.013  0.177   0.193     0.172    0.000      0.098      0.112      0.154      0.167
qwen2511   0.058  0.228   0.243     0.204    0.000      0.141      0.181      0.209      0.203
klein4b    0.024  0.052   0.059     0.054    0.000      0.033      0.049      0.055      0.049
klein9b    0.136  0.203   0.234     0.279    0.000      0.140      0.195      0.230      0.262
```
**결론: 예산이 비슷한 체급(L∞ 16 vs 12)에서 Ours 가 FaceShield ε=12 에 진다.**
(klein9b 만 0.262 vs 0.234 로 앞섬)

---

## 3. 1024 실험

### 자산
```
보호본  base1024_fix/{init, cmua, anti}                  각 112장
        protected_m15_1024/{faceshield, faceshield_e8, faceshield_match}  각 112장
        g4_full                                          112장 (Ours 구형 G4)
        dfrap1024_diffswap_src                           112장 (DF-RAP, 용도 확인 필요)
스왑    base1024swaps_all/{init, cmua, anti}/{VAE 4종}    각 112장
        bench_m15/{model}_{dfrap, faceshield}            각 200장
        g4swaps/{model}                                  112장
        clean_swaps_m15/{model}                          198~200장
```

### 섭동량 (20장 실측, 소스=sources_celebahq)
```
기법              L∞ (평균/중앙)   PSNR↑
Initiative          9.0 /  9.0    35.60
CMUA                9.0 /  9.0    34.26
FaceShield ε=8      8.0 /  8.0    40.47
FaceShield         12.0 / 12.0    39.55
Anti-Forgery       13.0 / 12.0    46.43
Ours-G4 (구형)    128.4 /132.0    31.42   ← L∞ 10~16배, PSNR 은 최하위
```

### CIDR (ArcFace, n=112) — `bench1024_n112.md`
```
기법           qwen2511  qwen2509  klein9b  klein4b   평균
clean ISM       0.7418    0.5799   0.7528   0.6344      –
Initiative       0.189     0.151    0.128    0.200   0.167
CMUA             0.000     0.000    0.161    0.149   0.078
Anti-Forgery     0.090     0.099    0.000    0.065   0.064
DF-RAP           0.000     0.025    0.000    0.012   0.009
FaceShield       0.260     0.119    0.309    0.190   0.220
Ours-G4 (구형)    0.587     0.322    0.580    0.463   0.488
```
**결론: 구형 G4 가 4종 전부 1위, 평균 0.488 로 FaceShield(0.220)의 2.2배.
단 L∞ 가 128 로 베이스라인의 10~16배이고 PSNR 은 오히려 최하위(31.42).**

---

## 4. 두 실험을 겹쳐 읽으면

```
                        Ours     최고 베이스라인      예산(L∞)
1024 · n=112 · 무제약   0.488    0.220 FaceShield    128 vs 8~13   압승
 256 · n=20  · 예산맞춤 0.203    0.243 FS ε=12        16 vs 12      패배
```

**예산을 맞추면 진다.** 1024 의 압승은 L∞ 128 에서만 성립하고, 그 설정은 PSNR 로도
모든 베이스라인보다 나쁘다 — 즉 "덜 보이면서 더 세다" 가 아니라 "더 보이고 더 세다".

---

## 5. 빠진 것

- **1024 × 예산 제약 Ours**: 없음. 현행 CW τ 설정의 112장 행이 비어 있다(한 칸 5~6일).
- **DF-RAP·FaceShield 1024 L∞**: `bench_m15` 스왑은 있으나 대응 보호본 경로가 불명확.
  위 L∞ 표의 FaceShield 는 `protected_m15_1024` 기준이고 bench_m15 스왑과 같은 자산인지 미확인.
- **256 깊은 τ**: 256 에서 τ_vae < 0.65 는 한 번도 안 돌렸다. 1024 에서 τ 눈금이 거의
  무력했던 것과 대조적으로, 256 에서는 τ0.65 한 칸으로 보호본 자기유사가 0.790 까지 내려간다.
