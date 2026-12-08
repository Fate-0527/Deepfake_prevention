# 07 — VAE 공격 변형: FaceShield ε12 를 모든 모델에서 이길 수 있는가 (2026-11-12 ~ 11-18)

## 질문

06 까지의 보호본은 DiT 에서는 앞서지만 GAN·Diffusion 일부에서 FaceShield ε12 에 진다. 이 단위에서는 공격의 구성 요소를 하나씩 바꿨다.

1. 어느 VAE 를 공격하는가? (Qwen-Image VAE / FLUX.2 VAE)
2. 얼굴 마스크를 쓰는가?
3. 신원 항에 어느 인코더를 쓰는가? (ArcFace r50 / IRSE-101)

목표는 화질(PSNR·SSIM)과 방어(CIDR·인식률) 모두에서 FaceShield ε12 를 넘는 것이다.

## 평가셋과 비교 기준

- **검증 / 테스트 분할 (11-15)**: τ 실험에 쓴 50쌍이 검증셋이다. 테스트셋은 검증셋과 신원이 겹치지 않는 200쌍(test200)이다.
  정본 200쌍에 τ 선정용 50쌍이 섞여 있던 누수를 없앴다. 명세는 [../common/data/split_celeba/](../common/data/split_celeba/) 에 있다.
- **test200 벤치마크** (`runs/t200`, [results/t200/](results/t200/)): clean 과 비교군 6종을 10모델 × 200쌍으로 다시 돌렸다. 결측과 검출 실패는 없었다.
  비교군 평균 CIDR: FaceShield ε12 0.282 · ε8 0.255 · DF-RAP 0.115 · Initiative 0.081 · CMUA 0.053 · Anti-Forgery 0.035.
- 변형 실험은 비용 때문에 검증셋 안의 1장(img00000025), 6장, 20장(T5 이미지)으로 돌렸다. 기준은 같은 이미지의 FaceShield ε12 다.

![test200 ISM·CIDR](results/t200/table3_ism_cidr.png)

## 런과 결과 (시간 순)

| 런 | 내용 | 결과 |
|---|---|---|
| `t5_v035i005` (+`t5fill256`) | 무예산 C&W, Qwen VAE, τ 0.35/0.05 × 20장 × 10모델 | FaceShield ε12 대비 62비교 중 38승. SimSwap·DiffFace·UniFace·Qwen 에서 진다 |
| `nomask256_v035i005`, `fluxvae256_v035i005` | 2×2: VAE(Qwen / FLUX.2) × 얼굴 마스크(켬 / 끔), 1장 × 8모델 | FLUX.2 VAE 잠재는 아주 싸게 움직인다(보호본 PSNR 46.8). 하지만 Qwen 으로는 전이되지 않는다. Qwen 에서 마스크를 꺼도 이득이 없다 |
| `decoy256_p1` | 신원 항을 "다른 사람(디코이)에 가까워지기" 로 바꿈 | 눈으로 보이는 변화는 DiffFace 하나였다. SimSwap 은 인식기 기준으로 디코이 본인인데 눈에는 원본 합성과 같은 얼굴이었다 |
| `fxlad256_n6`, `qxlad256_n6` | FLUX.2 / Qwen VAE τ 사다리, 6장 (신원 항 r50 τ_id 0.05 포함) | 이후 실험은 이 사다리의 FLUX.2 τ 0.10 칸을 기준으로 삼았다 |
| `fxvo256_n6` | FLUX.2 VAE τ 0.10 만 (신원 항 없음) | 보호본 PSNR 52.3, SSIM 0.996 으로 원본과 사실상 같다. 그런데도 klein9b ISM 이 0.639 → 0.294 로 떨어졌다. GAN·Diffusion 으로는 전이되지 않았다(CIDR ≤ 0.003) |
| `fxid256_n6` | FLUX.2 τ 0.10 + r50 τ_id −0.20 / −0.40 | τ_id −0.40 에서 CIDR 평균 0.279(FaceShield ε12 0.255), 9모델 중 5승, 보호본 42.88 dB. SimSwap 0.123 vs 0.438, DiffFace 0.153 vs 0.507 로 진다 |
| `odeep256_p1` | Qwen VAE 무예산 C&W 의 τ 를 0.35/0.05 보다 더 깊게, 1장 | UniFace·Qwen 은 일부 뒤집혔다. 하지만 SSIM 이 0.86~0.91 로 FaceShield(0.96)를 구조적으로 넘지 못한다 |
| `irs256_p1` | 신원 항을 IRSE-101 로 (FaceShield 와 같은 가중치), 1장 | DiffFace 는 이기고(CIDR 0.559 vs 0.423), SimSwap 은 FaceShield 에 가까워진다(0.417 vs 0.423). 대신 BlendSwap·InstantID·DiffSwap 이 T5 보다 크게 떨어진다. 두 인코더가 서로를 보완한다 |
| `vmid256_p1` → `vmid256_n20` | 2×2×2 요인 실험: VAE × 마스크 × 신원 인코더, 20장 × 10모델 | 아래 표 |

**FaceShield 가 이기는 모델의 이유** ([results/enc_probe_t200/summary.md](results/enc_probe_t200/summary.md), test200):
각 기법이 각 모델의 신원 인코더를 얼마나 움직이는지 쟀다.
- FaceShield ε12 는 SimSwap·DiffFace 가 쓰는 IRSE-101 을 cos −0.024 까지 움직인다. 우리 CW-8 은 0.737 에 그친다.
- 반대로 우리 CW-8 은 BlendSwap 인코더(0.227)와 DiffSwap·InstantID 인코더(0.132)를 크게 움직인다. FaceShield 는 둘 다 0.74~0.75 다.
- 이 차이는 위 런들의 모델별 승패와 잘 맞는다. 결국 그 모델이 쓰는 인코더를 누가 공격했는지가 승패를 가른다.

## 요인 실험 결과 (`vmid256_n20`, 20장 × 10모델, [results/cmp10_vmid/n20/summary/summary.md](results/cmp10_vmid/n20/summary/summary.md))

![칸별 결과](results/cmp10_vmid/n20/summary/summary_cells.png)

- "Table 1" 은 보호본 PSNR·SSIM 이 모두 FaceShield ε12 이상인지를 뜻한다. "Wins" 는 10모델 중 CIDR 로 FaceShield ε12 를 이긴 모델 수다.
- 인식률은 보호본 합성이 소스로 인식된 비율이다(FAR 0.1%). 보호하지 않은 원본 합성은 IR-SE50·ArcFace 모두 88% 다.

![요인별 효과](results/cmp10_vmid/n20/summary/summary_factors.png)

- **FLUX.2 VAE 칸 4개는 모두 화질 기준을 통과했다**(PSNR 42.9~44.8, SSIM 0.984~0.989). CIDR 평균도 0.276~0.283 으로 FaceShield ε12(0.271)보다 조금 높다.
  이긴 모델은 10개 중 4~5개다.
- **Qwen VAE 칸은 CIDR 이 더 높지만**(0.289~0.306) 화질 기준을 모두 통과하지 못했다.
- 얼굴 마스크를 끄면 SSIM 이 떨어지고(0.962 → 0.930) CIDR 은 거의 같다.
- 신원 인코더는 상보적이다. r50 칸은 BlendSwap·InstantID·DiffSwap 을, IRSE-101 칸은 SimSwap·DiffFace 를 이긴다.
- IR-SE50 인식률은 8칸 모두 49~56% 로 FaceShield ε12(60%)보다 낮다. 그래도 보호본 합성의 절반 이상이 여전히 소스로 인식된다.

## 결론 (11-18 기준)

- 10모델 모두에서 FaceShield ε12 를 이기는 칸은 없다. UniFace 는 어느 칸도 이기지 못했고, 화질 기준을 통과한 FLUX.2 칸은 Qwen 2종을 이기지 못했다.
- FLUX.2 VAE 항은 거의 보이지 않는 섭동으로 klein 계열을 흔든다. 화질에서는 확실히 이긴다.
- 신원 항은 공격한 인코더를 쓰는 모델에만 듣는다. IRSE-101 을 넣으면 SimSwap·DiffFace 를 이기지만, 그것은 FaceShield 와 같은 화이트박스 조건이 된다.
- CIDR 이 올라도 눈에 띄는 교란은 일부 모델에서만 나왔다. 파일럿(1장) 육안 판정에서는 klein 2종(FLUX.2·마스크 끔 칸)과 SimSwap·DiffFace(IRSE-101 칸) 뿐이었다.

## 주의

- `results/cmp4_fs12_cw8_fx010_u005/` 는 폐기본이다(`SUPERSEDED.md`). 표 1 PSNR 을 장별 PSNR 평균으로 내서 0.3~0.5 dB 높게 나왔다.
  정본은 평균 MSE 로 계산한 `cmp5_origcw` 이후 표다.
- `vmid256_n20_gd/`, `cmp10_vmid/n20_gd/` 는 GAN·Diffusion 6모델만 먼저 채점한 중간 보고다. 최종본은 `vmid256_n20/`, `cmp10_vmid/n20/` 이다.
- IR-SE50 은 CIDR 채점 인코더라 공격에 쓰지 않았다. 공격용 "IRSE" 는 IRSE-101 이다.

## 파일

| 경로 | 내용 |
|---|---|
| `runs/<런>/` | config, 이미지 목록, 체크리스트, 원격 실행기(`bw_pilot.py`, `bw_main.py`), 후속 체인(`after_*.sh`), 채점·요약 스크립트 |
| `runs/t200/` | test200 벤치마크 실행(`pilot.sh`, `main.sh`)과 표 생성(`make_t200_tables.py`) |
| `results/<런>/` | 모델별 채점 CSV (`prot.csv`, `swap_<모델>.csv`) |
| `results/<런>.md` | 런별 결과 보고 |
| `results/cmp*/` | FaceShield ε12 대비 비교 표 (`build_metrics.py`, `make_tables.py`, 표 1~4) |
| `results/PLAN_test200.md` | test200 커버 계획 |

공격 스크립트는 저장소의 `Prevention/` 바로 아래에 있다:
[`attack_cw_unbounded.py`](../../attack_cw_unbounded.py), [`attack_cw_nomask.py`](../../attack_cw_nomask.py),
[`attack_cw_vaesel.py`](../../attack_cw_vaesel.py)(`--vae qwen|flux2`, `--no_face_mask`, `--irse_only`, `--r50_only`; 요인 실험에 사용),
[`attack_cw_decoy.py`](../../attack_cw_decoy.py), [`attack_cw_lowpass.py`](../../attack_cw_lowpass.py)(`irs256_p1` 에 사용).

## 실행

```bash
cd /data2/deepfake/exp256
bash runs/t200/pilot.sh && bash runs/t200/main.sh     # test200 벤치마크 (보호본 → 스왑 → 채점 → 표, 단계마다 메일)
python runs/vmid256_n20/bw_main.py                    # 요인 실험 공격 (원격 Blackwell, 3개 동시)
bash runs/vmid256_n20/after_vn3.sh                    # 스왑 → 채점 → 표 → 그리드
```

원격 공격 환경은 `~/miniforge3/envs/instantid`, 채점은 `/data2/cache/pipeline/envs/frscore`, 표와 그리드는 `~/miniforge3/envs/comfy` 를 썼다.
