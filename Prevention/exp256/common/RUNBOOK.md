# exp256 실험 운영 매뉴얼

256 해상도, 소스 200 · 타깃 200 (1:1), CelebA-HQ + VGGFace2-HQ.
마지막 갱신 2026-09-25.

---

## 1. 지금 무엇이 돌고 있는지 보기

```bash
bash /data2/deepfake/exp256/status.sh
```

보호본 장수, 스왑 장수(전체 8,000장 대비 진행률), 실행 중인 프로세스, GPU 사용량,
최근 로그를 한 번에 보여 준다.

개별 로그를 직접 보려면 (경로는 전부 `/data2/deepfake/DeepFake_Prevention/Prevention/`):

| 로그 | 내용 |
|---|---|
| `exp256_prot_ours.log` | 제안 기법 보호본 진행 (조건별 완료 줄) |
| `exp256_prot_fs.log` | FaceShield 보호본 진행 |
| `exp256_attack.log` | 공격 원시 출력 (tqdm 진행바 포함) |
| `exp256_fs.log` | FaceShield 원시 출력 (자체 진행바) |
| `exp256_swap_driver.log` | 스왑 체인 요약 (모델별 완료 줄) |
| `exp256_swaps.log` | 스왑 원시 출력 (tqdm 진행바 포함) |

진행바는 캐리지 리턴을 쓰므로 이렇게 봐야 읽힌다.

```bash
tail -f exp256_swaps.log | tr '\r' '\n'
```

---

## 2. 디렉터리

모든 산출물은 `/data2/deepfake/exp256/` 아래에 있다.

```
exp256/
├── src256/{celeba,vgg}/          원본 소스 200장 (256, png)   ← 보호 안 된 원본
├── srcjpg/{celeba,vgg}/          같은 소스의 jpeg 사본 (공격 입력용)
├── tgt256/{celeba,vgg}/          타깃 200장 (256)
├── prot/{celeba,vgg}/            ★ 방어 적용된 이미지
│   ├── ours8/    제안 기법 eps 8
│   ├── ours12/   제안 기법 eps 12
│   ├── fs8/      FaceShield eps 8
│   └── fs12/     FaceShield eps 12
├── swaps/{celeba,vgg}/           ★ 합성 결과
│   └── {clean,ours8,fs8,ours12,fs12}/{klein4b,klein9b,qwen2511,qwen2509}/
├── csv/                          페어 목록 (clean_*.csv = 로컬 경로, bw_*.csv = Blackwell 경로)
├── results/                      채점 결과 CSV (채점 후 생성)
├── status.sh                     진행 상황 확인
└── RUNBOOK.md                    이 문서
```

파일명은 전부 `{소스ID}.png`다. CelebA는 `img00000000.png`, VGG는 `n000002_0001_01.png` 형식.
원본 출처는 `/data2/deepfake/face_swap_dataset/meta/manifest_{celeba,vgg}.csv` 에 기록돼 있다.

---

## 3. 실험 구성

| 항목 | 값 |
|---|---|
| 해상도 | 소스·타깃 모두 **256** (선행 연구 ICML 벤치마크·NullSwap·ID-Eraser와 동일) |
| 데이터 | CelebA-HQ 200쌍 + VGGFace2-HQ 200쌍, 신원 400개 전부 고유, 나이 18세 이상 |
| 제안 기법 | 신원 항 **w600k_r50 단독**, **200스텝**, eps 8과 12 |
| 비교군 (1단계) | FaceShield eps 8, eps 12 |
| 합성 모델 (1단계) | DiT 4종 — Qwen 2509, Qwen 2511, Klein 4B, Klein 9B |
| 자원 | 보호본: Blackwell(제안) + 로컬 GPU1(FaceShield) / 스왑: **Blackwell 전담** |

진행 순서는 CelebA 5개 조건을 모두 끝낸 뒤 VGG로 넘어간다.
한쪽이 끊겨도 한 데이터셋은 온전히 확보하기 위해서다.

---

## 4. 예상 시간

| 단계 | 소요 |
|---|---|
| 보호본 (제안 800장 + FaceShield 800장) | 약 3.5시간 |
| 스왑 — 조건 하나당 (200쌍 × DiT 4종) | 약 8.5시간 |
| 스왑 — 전체 (10개 조건·데이터셋 조합) | **약 3.5일** |
| 채점 | 약 3시간 |

Blackwell 쌍당 152.6초 중 **142초가 Qwen 2종**이다. 시간을 줄이려면 Qwen을 건드리는 수밖에 없다.

---

## 5. 중간에 개입하기

### 멈추기

```bash
pkill -f exp256_swaps.sh          # 체인만 중단 (진행 중인 모델은 끝까지 감)
ssh -p 2222 deepfake@BLACKWELL_HOST 'pkill -f qwen_batch_lora_pair.py; pkill -f klein_swap_pair.py'
```

### 이어서 돌리기

체인을 그대로 다시 실행하면 된다. **이미 200장이 찬 조건·모델은 건너뛴다.**

```bash
cd /data2/deepfake/DeepFake_Prevention/Prevention
nohup bash /data2/deepfake/exp256/exp256_swaps.sh > exp256_swap_driver.log 2>&1 &
```

### 순서 바꾸기

`exp256_swaps.sh` 안의 두 반복문이 순서를 정한다.

```bash
for ds in celeba vgg; do          # 데이터셋 순서
 for cond in clean ours8 fs8 ours12 fs12; do   # 조건 순서
   for m in klein4b klein9b qwen2511 qwen2509; do  # 모델 순서
```

급한 것을 앞으로 옮기면 된다. 예를 들어 `clean ours8` 만 남기면 그 두 조건만 돈다.

### 범위 줄이기

| 하고 싶은 것 | 방법 | 절약 |
|---|---|---|
| Qwen 2509 빼기 | 모델 목록에서 제거 | 전체 3.5일 → 1.8일 |
| VGG 나중으로 | `for ds in celeba` 로 변경 | 절반 |
| 조건 줄이기 | eps 12 두 조건 제거 | 40% |

---

## 6. 검증 지점

**보호본이 끝나면** 예산이 설정값과 맞는지 본다. `exp256_prot.sh` 가 끝에 자동으로 출력하며,
따로 확인하려면 L∞ 중앙값이 각각 8, 12 여야 한다.

**Clean 스왑이 끝나면** 모델별 clean ISM(방어 없이 합성했을 때 소스 신원 유사도)을 본다.
정상 범위는 0.4~0.7이다. **Klein 4B 주의** — 파일럿(30장)에서 256 입력일 때 0.221까지
떨어졌다. 여기서도 낮으면 그 모델의 CIDR은 해석에 주의가 필요하다(방어가 아니라 해상도 탓).

**각 조건이 끝나면** 200장이 다 찼는지 본다. 얼굴 검출 실패로 몇 장이 빠질 수 있고,
그 경우 채점은 공통 교집합으로 한다.

---

## 7. 이후 단계 (아직 시작 안 함)

| 단계 | 내용 | 추가 시간 |
|---|---|---|
| 2단계 | 같은 5조건에 GAN 4종 + Diffusion 4종 추가 | 약 2.6일 (로컬 GPU) |
| 3단계 | 방어 4종 추가 (Initiative **init128up**, CMUA, Anti-Forgery, DF-RAP) × 12모델 | 약 5일 |

Initiative는 원 학습 해상도(128)에서 생성한 뒤 256으로 확대하는 **init128up** 방식으로 정했다.

---

## 8. 알려진 제약

- **로컬 GPU0은 다른 사용자가 41GB 사용 중**이다. 우리는 GPU1과 Blackwell만 쓴다.
- **로컬에 Klein 9B가 없다**(4B만 캐시됨). DiT는 전부 Blackwell에서 돌린다.
- **GPU1에 Klein 4B를 올리면 메모리가 빠듯하다.** FaceShield와 동시에 돌리면 OOM 난다.
- `/tmp` 는 재부팅 시 사라진다. Blackwell의 `/tmp/exp256/` 은 작업용 사본일 뿐이고,
  원본은 전부 `/data2/deepfake/exp256/` 에 있다.

---

## 9. 설계 근거 (요약)

| 결정 | 근거 |
|---|---|
| 해상도 256 | 선행 연구 3편이 모두 256. 비교군 전부를 원 설정으로 넣을 수 있는 유일한 해상도 |
| 스텝 200 | 400스텝은 CIDR +13% 대신 LPIPS 30% 악화. 화질이 유일한 약점이라 200 유지 |
| 신원 항 r50 단독 | 112장 절제에서 DiT 4종 전부 앙상블보다 우세 (0.353 대 0.306) |
| DiT 우선 | 논문의 표적 경로가 VAE 인코더이며, 기존 방어가 가장 크게 무너지는 계열 |

해상도별 파일럿 수치(9장·30장), 스텝 곡선, 비교군 해상도 제약은
`paper/results/res30_resolution.csv` 와 세션 기록에 남아 있다.

---

## X. 육안 그리드 — 포맷 고정 (사용자 확정 2026-11-12)

**결과 판단은 지표가 아니라 그리드로 한다.** 모든 그리드는 아래 5열을
**이 순서 그대로** 쓴다. 열 추가·삭제·순서 변경 금지.

| 열 | 내용 |
|---|---|
| (1) | 원본 소스 이미지 |
| (2) | 보호본 소스 이미지 |
| (3) | 타깃 이미지 |
| (4) | 원본 합성 이미지 |
| (5) | 보호본 합성 이미지 |

(4)↔(5) 가 육안 판정선이고, (1)↔(2) 가 비가시성 판정선이다. (3) 은 합성이
설계대로 페어링됐는지(배경이 타깃에서 왔는지) 같은 그림에서 바로 확인시킨다.

정본 도구는 하나뿐이다 — **`tools/make_grid5.py`**. 런마다 `make_*_grid.py` 를
새로 쓰지 말 것(과거 스크립트들은 열 구성이 제각각이라 폐기 대상).

```bash
PY=/data2/cache/pipeline/envs/frscore/bin/python   # cv2+PIL 있는 환경

# 본실험 레이아웃 (prot/<ds>/<cond>, swaps/<ds>/<cond>/<model>)
$PY tools/make_grid5.py --preset main --ds celeba \
    --ids img00000002,img00000009 --rows image --models qwen2511 \
    --conds "o200e8:Ours eps8,fs8:FaceShield eps8" --out results/grids

# 런 로컬 레이아웃 (runs/<run>/out/main/<cond>, runs/<run>/swaps/<model>/<id>__<cond>.png)
$PY tools/make_grid5.py --preset runlocal --run tau_id_070 \
    --ids runs/tau_id_070/ids_main.txt --rows cond \
    --models qwen2509,qwen2511,klein4b,klein9b \
    --conds "V070_I070:τ 0.70/0.70,V070_Im020:τ 0.70/-0.20" \
    --annot runs/tau_id_070/RESULT.json
```

- `--rows cond|image|model` — 행에 무엇을 깔지만 고른다. 열은 불변.
- `--annot RESULT.json` — 행 라벨에 CIDR 병기(지표/육안 해리를 한 눈에).
- `--prot-override COND=템플릿` — 특정 칸의 보호본만 다른 런에 있을 때.
- 타깃은 `csv/clean_<ds>.csv` 의 `pair_id → target` 로만 뽑는다(정렬 zip 금지).
- 없는 파일은 검은 타일이 아니라 빨간 `MISSING` 으로 표시되고 stderr 에 집계된다.
