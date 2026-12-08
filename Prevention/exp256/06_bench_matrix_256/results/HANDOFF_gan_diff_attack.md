# 인수인계 — 무계 CW(τ 0.65/0.65)를 GAN·Diffusion 스왑 모델에 공격

작성 2026-11-10 · 대상 독자: **이 작업을 이어받는 새 세션** (맥락 없음 가정)

---

## 0. 목표

지금까지 공격 대상이 **DiT 편집기 4종**(Qwen2509/2511, Klein4B/9B)뿐이었다.
같은 방법론(**무계 CW, τ_vae 0.65 / τ_id 0.65**)을 **GAN 3종 · Diffusion 3종**에
적용해 전이되는지 본다.

```
GAN        SimSwap, UniFace, BlendFace
Diffusion  DiffFace, DiffSwap, InstantID
```

---

## 1. 이 작업의 핵심 가설 — 반드시 먼저 이해할 것

우리 손실은 **두 항**이다.
```
loss = ||delta||^2 + c * ( w_vae * hinge(s_vae - tau_vae) + w_id * hinge(s_id - tau_id) )
  s_vae : Qwen/Flux VAE 인코더 잠재의 코사인 (얼굴 마스크 영역)
  s_id  : ArcFace(glintr100 / w600k_r50) 임베딩의 코사인
```

**두 항의 인과 경로가 모델군마다 다르다.**

| 모델군 | VAE 항 | ID 항 |
|---|---|---|
| DiT 편집기 (Qwen/Klein) | **온패스** — 이 VAE 를 직접 쓴다 | **오프패스** — ArcFace 를 안 쓴다 |
| GAN·Diffusion 스왑 | **오프패스** — 다른 인코더를 쓴다 | **온패스일 가능성** — 다수가 ArcFace 계열로 신원을 읽는다 |

2026-07 에 확인된 원칙: **"ID 임베딩 공격은 대상 파이프라인이 그 임베딩을 쓸 때만 통한다."**
InstantID 는 ArcFace 를 쓰므로 통했고, Qwen 은 안 써서 안 통했다.

→ **GAN·Diffusion 에서는 ID 항이 주된 레버이고 VAE 항은 기여가 적을 수 있다.**
   τ_id 0.65 가 그 모델군에 적절한 깊이인지는 미검증이다. DiT 기준으로 고른 값이다.

---

## 2. 이미 있는 증거 — 다른 설정이지만 참고

`celeba_study/PILOT_table_corrected.md` (n=112, 1024, CIDR ArcFace)
```
모델                CMUA   Init   Anti  DF-RAP  FaceShield  Ours-VAEonly  Ours-Ensemble
SimSwap   [GAN]    0.009  0.007  0.098  0.345     0.323        0.000        0.555
UniFace   [GAN]    0.011  0.014  0.001  0.000     0.232        0.003        0.303
BlendFace [GAN]    0.000  0.008  0.000  0.006     0.184        0.054        0.463
DiffFace  [DIFF]   0.018  0.016  0.093  0.000     0.393        0.000        0.484
DiffSwap  [DIFF]   0.000  0.000  0.000  0.352     0.351        0.346        0.252
InstantID [DIFF]   0.010  0.032  0.004  0.027     0.248        0.092        0.584
```
**`Ours-VAEonly` 열이 핵심 증거다.** VAE 항만 쓰면 GAN 에서 0.000~0.054 로 **거의 0**이다
(DiffSwap 0.346 만 예외). 반면 ID 를 더한 `Ours-Ensemble` 은 0.25~0.58.
→ **가설 1 을 강하게 뒷받침한다. GAN·Diffusion 에서 일하는 것은 ID 항이다.**

**주의 — 이 표의 Ours 는 지금 방법론이 아니다.**
`Ours-Ensemble` = 구형 G4 (예산 무제약, **L∞ 중앙값 128**, ID 항이 3-백본 앙상블).
지금 방법론은 **r50 단독 ID 항 + τ 0.65/0.65** 이고 L∞ 가 16(256)~45(1024) 수준이다.

---

## 3. 자산 현황

### 보호본 (무계 CW τ0.65/0.65)
```
256   runs/eot_ablate/out/main/B_k4m25/     20장   ← 현재 최대
1024  runs/tau_vae_1024/out/main/V065/       4장
```
**200장 규모가 없다.** 새로 생성해야 한다 (§5).

### 스왑 러너 (`Prevention/swap_runners/`)
```
swap_simswap_pair.py     env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]   conda env: simswap     ✅ 검증됨
swap_blendswap_pair.py   env: STAGE, OUT                           conda env: blendface   ✅ 검증됨
  └ 선행 prep_blendswap_pairs.py (PAIRS_CSV, STAGE, [SRC_OVERRIDE_DIR])
     ※ blendface env 에 tqdm 이 없다. 준비 단계는 instantid env 로 돌릴 것
swap_instantid_pair.py   env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]   conda env: instantid   ✅ 검증됨
swap_uniface_pair.py     동일 인터페이스                            가중치 ❌
DiffFace / DiffSwap      pair 러너 없음, 가중치 ❌
```

### 가중치
```
SimSwap    ✅ DF_RAP/SimSwap/checkpoints/people/ (1.1G)
BlendFace  ✅ BlendFace/checkpoints/blendswap.pth (3.0G)
InstantID  ✅ ~/.cache/huggingface/hub/models--InstantX--InstantID (4.0G)
UniFace    ❌  DiffFace ❌  DiffSwap ❌   ← 출처를 사용자에게 확인할 것
```
코드는 2026-11-10 에 git 에서 복구했다(DiffFace 67, DiffSwap 176, InstantID 50, IP-Adapter 59 파일).

### 참고 — 진행 중인 별건 (A1, 브랜치 `bench-matrix`)
`runs/a1_256gan/` 에서 256 × {SimSwap, BlendSwap, InstantID} × 9조건 × 200장 스왑이
돌고 있다. 그 9조건에는 **유계 CW(o200e8/o800e8/o800e12)만 있고 무계 τ0.65/0.65 는 없다.**
러너 사용법과 드라이버 구조는 그 디렉터리를 참고하면 된다.

---

## 4. 평가 프로토콜

```
세트   csv/clean_celeba.csv — CelebA-HQ 앞200 ↔ 뒤200 역순 1:1 (정렬 zip 금지)
지표   ISM = cos(원본 소스, 보호본 합성), ArcFace antelopev2, det 320, thresh 0.05
       CIDR = max(0, 1 - (1-ISM_clean)/(1-ISM_prot))
유효성 clean 합성이 소스를 못 담으면(cos < 0.238) 제외. 모델별 유효 n 을 반드시 병기
1순위  육안 — 원본 합성 ↔ 보호본 합성이 눈에 다른가
```

**평가 인코더 누수 주의.** ID 항이 공격하는 ArcFace 와 평가 ArcFace 가 같은 계열이면
GAN·Diffusion 에서 수치가 부풀 수 있다. **IR-SE50 등 다른 백본으로 교차 확인**할 것.
DiT 에서는 ArcFace 가 오프패스라 문제가 없었지만, 여기서는 온패스라 상황이 다르다.

---

## 5. 권장 순서

### 1단계 — 20장으로 먼저 본다 (추가 공격 생성 없음)
`runs/eot_ablate/out/main/B_k4m25/` 20장을 그대로 쓴다.
SimSwap·BlendSwap·InstantID 3종 × (clean + B_k4m25) × 20장 = 120 스왑.
SimSwap 13초/200장, BlendSwap 준비가 병목(24초/장), InstantID 745초/200장.
**20장이면 수십 분.** 여기서 CIDR 과 육안이 나온다.

### 2단계 — 신호가 있으면 200장으로 확장
무계 CW τ0.65/0.65 를 256 에서 200장 생성해야 한다.
256 은 장당 약 16분 → **200장 ≈ 53시간 / GPU 1장**, 2장이면 27시간.
(1024 는 장당 2.21시간이라 200장에 4.5일. 해상도 선택은 §6 참조)

### 3단계 — 항 절제
GAN·Diffusion 에서 어느 항이 일하는지 가른다.
```
w_vae=1, w_id=0   VAE 단독
w_vae=0, w_id=1   ID 단독
w_vae=1, w_id=1   현행
```
256 에 기존 자산이 있다: `runs/term_isolation/` (VAE 단독 8칸 · ID 단독 6칸, 각 3장).
**스왑만 돌리면 바로 읽을 수 있다.**

---

## 6. 해상도 — 미결 쟁점

```
입력      Qwen VAE      Klein VAE    GAN/Diff
 256     1024x1024      256x256      모델마다 자체 전처리
1024     1024x1024     1024x1024     "
```
DiT 에서는 **1024 가 유일하게 두 인코더 입력이 같아** 전이성에 유리하다(사용자 판단).
그러나 측정상 1024 에서 우리 방법이 약하다 — τ 를 0.20 까지 내려도 보호본
자기유사가 0.944 에 머물러 256 한 칸(0.790)에 못 미친다.

**GAN·Diffusion 은 자체 검출·정렬·크롭을 하므로 사정이 또 다르다.**
1단계를 **256·1024 양쪽으로** 돌려 비교하는 것을 권한다(20장이라 비용이 작다).

---

## 7. 함정

- `${VAR:+NAME=val} cmd` 는 대입문이 아니라 **명령어**로 취급된다. `env NAME=val cmd` 를 쓸 것.
- `pgrep -f <패턴>` 은 자기 명령문을 담은 셸을 잡는다. 패턴을 대괄호로 가릴 것.
- `ssh host "nohup cmd &"` 는 반환되지 않는다. `ssh -n host "... </dev/null >log 2>&1 & exit 0"`.
- 원본 러너·방어기법 코드는 **수정 금지**. 복사본을 만들어 쓴다.
- GPU 는 타인 작업이 자주 쓴다. `nvidia-smi` 확인 후 사용.

---

## 8. 관련 문서

```
results/HANDOFF_bench_matrix.md     벤치마크 행렬 채우기 (브랜치 bench-matrix)
results/score200_256.md             256·200장 베이스라인 채점
results/BASELINE_INVENTORY.md       256/1024 자산 전수
celeba_study/PILOT_table_corrected.md   n=112 1024 벤치마크 (§2 출처)
runs/attn_cw/README.md              어텐션 교란 (별개 시도, 기각됨)
```
