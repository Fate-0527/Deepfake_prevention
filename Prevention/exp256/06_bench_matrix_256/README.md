# 06 — 256 벤치마크 행렬과 깊은 τ (2026-11-10 ~ 11-13)

## 질문

1. 논문 정의 CIDR 로 다시 채점하면 01 의 예산 안 보호본(Ours CW-8 / CW-12)은 비교군과 어떤 차이가 나는가?
2. 교체 모델을 DiT 4종에서 GAN·Diffusion 을 더한 10종으로 넓히면 어떻게 되는가?
3. 256 에서 τ 를 0.65 아래로 깊게 밀면 합성 인물이 눈에 띄게 바뀌는가?

## 설정

- **채점기 교체 (11-10)**: CIDR 을 Baek et al. ICML 2026 정의 그대로 계산한다([../common/scripts/score_paper_cidr.py](../common/scripts/score_paper_cidr.py)).
  옛 채점과 다른 점은 세 가지다: 인코더(antelopev2 → IR-SE50), 장별 평균, clean 필터 없음.
- **교체 모델 10종**:
  - GAN: SimSwap, BlendSwap, UniFace
  - Diffusion: InstantID, DiffSwap, DiffFace
  - DiT: Qwen-Image-Edit 2509 / 2511, FLUX.2-klein 4B / 9B
- **비교군**: Initiative, Anti-Forgery, CMUA, DF-RAP, FaceShield ε8 / ε12. CMUA 의 256 실행기는 `scripts/prot_cmua256.py` 다.
- **데이터**: 정본 200쌍 (`common/data/csv/clean_celeba.csv`)

## 결과

**논문 정의로 다시 채점** (200장, [results/paper_cidr_256.md](results/paper_cidr_256.md)): DiT 4종 평균 CIDR 은 Ours CW-8(800) 0.260, FaceShield ε8 0.205 였다.
DiT 4모델 각각에서 Ours CW-8 이 모든 비교군보다 높았다. 01 의 옛 채점에서 보이던 2배 넘는 격차는 1.27배로 줄었다.

**10모델 행렬** ([results/matrix256_metrics.md](results/matrix256_metrics.md), CIDR IR-SE50):

| 기법 | GAN | Diffusion | DiT | 전체 |
|---|---|---|---|---|
| FaceShield ε8 | 0.321 | 0.251 | 0.205 | 0.254 |
| FaceShield ε12 | 0.358 | 0.270 | 0.233 | 0.282 |
| Ours CW-8 (800) | 0.315 | 0.267 | 0.260 | 0.279 |
| Ours CW-12 (800) | 0.329 | 0.278 | 0.273 | 0.291 |

- **우리 우위는 DiT 에서만 뚜렷하다.** GAN 에서는 FaceShield ε12 가 앞선다(SimSwap 0.457 vs 0.211, DiffFace 0.537 vs 0.269).
  BlendSwap, InstantID, DiffSwap 에서는 우리가 크게 앞선다.
- **FaceShield 는 SimSwap·DiffFace 에 화이트박스다.** FaceShield 가 공격하는 ArcFace 가중치 두 개는 SimSwap 의 `arcface_checkpoint.tar` 와 md5 가 같다.
  DiffFace 의 신원 인코더도 그 가중치와 비트 단위로 같다.
- 보호본 화질: Ours CW-8 PSNR 38.17 · LPIPS 0.0317, FaceShield ε8 37.03 · 0.0249. PSNR 은 우리가, LPIPS 는 FaceShield 가 낫다.

**clean 합성의 유효성**: 보호하지 않은 원본 합성이 소스 신원을 담는지 검사했다(IR-SE50 ≥ 0.322, ArcFace ≥ 0.238).
200쌍 중 탈락 수는 DiffSwap 138, klein9b 25, InstantID 19 였다. 8모델이 모두 유효한 쌍은 58쌍뿐이다.

**CIDR 이 육안보다 크게 보이는 이유** (11-13, DiT, Ours ε8):
- CIDR 은 남은 격차의 비율이라, 값이 커져도 절대 ISM 은 인식 임계 위에 남는다.
- FAR 0.1% 기준 보호 성공률은 qwen2509 15.5%, qwen2511 13.0%, klein9b 23.0% 다. 보호본 합성 대부분이 여전히 소스로 식별된다.

**256 에서 τ 를 깊게** ([runs/tau_deep_256/RESULT.md](runs/tau_deep_256/RESULT.md), 6칸 × 5장 × qwen2511·klein9b):
- 256 에서는 τ 두 손잡이가 모두 듣는다. τ_vae 는 비싸고(0.65 → 0.20 에 L∞ 16 → 51), τ_id 는 싸다(0.65 → 0.35 에 L∞ 16 → 20).
- klein9b 는 육안 판정을 통과했다. E(0.35/0.35)·F(0.20/0.20) 칸에서 5장 중 3~4장이 다른 사람이 됐고, 인식률은 100% → 20% 로 떨어졌다.
  권장 작업점은 E 0.35/0.35 로 기록됐다(보호본 PSNR 38.31, L∞ 30).
- qwen2511 은 5장 중 4장이 모든 칸에서 같은 사람이었다. CIDR 은 0.174 → 0.358 로 올랐지만 눈에는 그대로였다.
  **Qwen 에서는 CIDR 상승과 육안 교란이 갈린다.**
- 이 런의 DiT 스왑은 본실험 스왑과 픽셀 값이 달라서, 결과는 런 내부 비교로만 쓴다.

**τ_id 만, 그리고 두 축을 같이 깊게** (1장 img00000002 × DiT 4종):
- `runs/tau_id_070`: τ_vae 를 0.70 에 묶고 τ_id 만 내리는 사다리.
- `runs/tau_v035_i005`: 같은 조건에서 τ 0.35/0.05. 4모델 모두 원본 합성과 보호본 합성이 같은 사람이었다.
  보호본 PSNR 은 34.78 로 얕은 칸(45.09)보다 10 dB 낮았고 격자 무늬가 보였다.

**신원 항의 전이** (`runs/tau_lo256`, 1장 × 35칸 × 8모델, [results/tau_lo256.md](results/tau_lo256.md)):
- 공격용 r50 신원 항은 같은 insightface 계열(antelopev2)에는 꽤 전이되지만, 평가용 IR-SE50 에는 거의 전이되지 않는다.
- 0.35/0.05 칸 보호본의 r50 코사인은 −0.010 이었지만 IR-SE50 은 0.839 였다.

**신원 주입 단 공격 검토** ([runs/inj_probe/RESULT.md](runs/inj_probe/RESULT.md)): IDGuardian(CVPR 2026) 방식의 신원 주입 단 항을 붙이기 전에 중복 여부를 쟀다.
신원 조건만 보호본으로 바꿨을 때 DiT 출력(속도)의 변화량은 s_vae 로 거의 완전히 설명됐다(R² 0.9924). τ_id 축의 효과는 측정 잡음 안이었다.
우리 구조에서는 중복이라 붙이지 않았다.

## 결론과 다음 단계

- 논문 정의 채점에서도 DiT 에서는 앞서지만, GAN·Diffusion 을 넣으면 FaceShield ε12 와 비슷하다.
- 지표가 올라도 눈에 띄는 교란은 klein 계열에서만 나왔다. 신원 항은 평가 인코더로 거의 전이되지 않는다.
- 다음 단계([../07_vae_attack_variants/](../07_vae_attack_variants/))에서는 τ 0.35/0.05 를 20장으로 확인했다.
  이어서 VAE(Qwen / FLUX.2), 얼굴 마스크, 신원 인코더(r50 / IRSE-101)를 바꿔 가며 FaceShield ε12 를 모든 모델에서 이길 조합을 찾았다.

## 파일

| 경로 | 내용 |
|---|---|
| `scripts/score_200_256.py`, `score_matrix256.py` | 200장 DiT 채점(옛 방식), 10모델 행렬 채점 |
| `scripts/prot_cmua256.py` | CMUA 256 보호본 생성 |
| `runs/a1_256gan/`, `a2_256diff/`, `b_256cmua/` | GAN·Diffusion 스왑 확장, CMUA 비교군 |
| `runs/run_score_all_tau.py`, `stage_*.py`, `score200_chain.sh`, `run_cmpA.py` | 채점 체인과 입력 정리 |
| `runs/tau_deep_256/`, `tau_id_070/`, `tau_v035_i005/`, `tau_lo256/` | 256 깊은 τ 파일럿 |
| `runs/inj_probe/` | 신원 주입 단 중복 검사 |
| `results/matrix256_*.md`, `matrix256/` | 행렬 지표, 모델별 CSV |
| `results/paper_cidr_256.md`, `score200_256.md` | 논문 정의 CIDR(정본), 옛 방식 CIDR |
| `results/PLAN_*.md`, `HANDOFF_*.md`, `BASELINE_INVENTORY.md` | 계획, 인수인계, 비교군 자산 목록 |

## 실행

```bash
cd /data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
$PY score_paper_cidr.py results/paper_cidr_256 qwen2509,qwen2511,klein4b,klein9b   # 논문 정의 CIDR
bash results/matrix256/run_score.sh   # 10모델 행렬: score_matrix256.py 를 CPU 24코어 10칸으로 병렬 실행 (약 89분)
```

GAN·Diffusion 스왑은 [../../swap_runners/](../../swap_runners/) 의 실행기와 환경을 쓴다.
