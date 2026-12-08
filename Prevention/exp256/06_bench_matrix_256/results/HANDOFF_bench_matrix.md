# 인수인계 — 벤치마크 커버리지 행렬 채우기

작성 2026-11-10 · 브랜치 `bench-matrix` (repo `/data2/deepfake/DeepFake_Prevention`)
대상 독자: **이 작업을 이어받는 새 세션**. 맥락이 전혀 없다고 가정하고 썼다.

---

## 0. 한 줄 요약

방어기법 **6종 × 해상도 2종(256/1024) × 생성모델 10종 = 120칸** 행렬을
공통 200장으로 채우는 작업. 현재 **256 쪽 A1 단계가 진행 중**이다.

---

## 1. 반드시 먼저 알아야 할 것

### 1.1 평가 세트 — 정본 200쌍
```
csv/clean_celeba.csv   (/data2/deepfake/exp256/csv/clean_celeba.csv)
CelebA-HQ 앞 200장(img00000000~img00000228) ↔ 뒤 200장(img00029786~img00029999)
정렬 리스트의 역순 zip 으로 1:1 대응. src+tgt=29999 같은 산술 규칙이 아니다.
```
**타깃을 정렬 zip 으로 다시 만들지 말 것.** 이 CSV 가 유일한 정본이다.

### 1.2 CIDR 과 유효 표본
```
CIDR = max(0, 1 − (1−ISM_clean)/(1−ISM_prot))
ISM  = cos(원본 소스, 합성 결과), ArcFace antelopev2, det_size 320, det_thresh 0.05
```
clean 합성이 소스를 못 담으면(ArcFace cos < 0.238, FAR=0.1% 임계) **CIDR 분모가
성립하지 않아 제외**한다. 그 결과 모델마다 유효 n 이 다르다.
```
256 기준:  qwen2509 187/200 · qwen2511 195/200 · klein4b 99/200 · klein9b 182/200
4모델 공통 90장 · klein4b 제외 3모델 공통 170장
```
**klein4b 는 모델 자체가 절반에서 스왑에 실패한다.** 표에 모델별 유효 n 을 반드시 병기.
평균 행은 공통 부분집합으로 내야 한다(모델별 필터로 평균 내면 서로 다른 집합의 평균).
→ 필터 유무로 순위는 바뀌지 않음을 확인했다(공통 90장 vs 모델별 필터, 상대 관계 동일).

### 1.3 가장 중요한 최신 결과 — 기존 결론이 뒤집혔다
`results/score200_256.md` (256 · 200장 · DiT 4종, 2026-11-10)
```
기법                 L∞   qwen2509 qwen2511 klein4b klein9b   평균   보호본PSNR
DF-RAP               6     0.082    0.017   0.052   0.109   0.065    36.54
FaceShield ε=8       8     0.253    0.262   0.096   0.230   0.210    37.05
FaceShield ε=12     12     0.280    0.298   0.106   0.253   0.234    36.50
Initiative           6     0.247    0.188   0.097   0.284   0.204    34.36
Anti-Forgery        14     0.000    0.000   0.005   0.000   0.001    44.77
Ours CW-8 (800st)    8     0.478    0.537   0.246   0.475   0.434    38.38
Ours CW-12 (800st)  11     0.482    0.549   0.253   0.477   0.440    38.97
```
**동일 예산(L∞ 8)에서 Ours 0.434 vs FaceShield 0.210 — 2.1배.** 4모델 전부 1위.
과거에 "예산 맞추면 진다"고 기록된 결론은 **틀렸다**. 그 근거였던 n=20 표의 "Ours" 는
무예산 CW 계보였고, 예산 제약 계보(`prot/celeba/o800e8`)는 처음부터 강했다.

---

## 2. 현재 커버리지

```
                256                           1024
            GAN/Diff 6종  DiT 4종         GAN/Diff 6종  DiT 4종
DF-RAP        A1 진행중   200 ✅           200(97유효)  200(97~115유효)
FaceShield ε8 A1 진행중   200 ✅           200(97유효)  200(97유효)
FaceShield ε12 A1 진행중  200 ✅              없음         없음
Initiative    A1 진행중   200 ✅           112(97유효)  112(97유효)
CMUA            없음        없음           112(97유효)  112(97유효)
Anti-Forgery  A1 진행중   200 ✅           112(97유효)  112(97유효)
```
**1024 베이스라인은 소스 세트가 다르다.** 112장 연구 세트
(`qwen_edit_attack/celeba_study/sources_celebahq`)로 만들어져 정본 200 과 **97장만 겹친다.**

---

## 3. 지금 돌고 있는 것 — A1

`/data2/deepfake/exp256/runs/a1_256gan/driver.sh` (setsid 로 백그라운드)

256 × {SimSwap, BlendSwap, InstantID} × 9조건 × 200장.
9조건 = clean + 베이스라인 5(dfrap/fs8/fs12/init/anti) + Ours 3(o200e8/o800e8/o800e12)

```
SimSwap    ✅ 완료   9조건 × 200장, 조건당 13초
BlendSwap  🔄 진행   준비(검출·크롭) 24초/장이 병목 → 9조건 12시간 예상
InstantID  대기
```
산출: `runs/a1_256gan/swaps/<model>/<cond>/<sid>.png`
로그: `runs/a1_256gan/logs/<model>.log`, `logs_driver.log`
메일: 모델 단위 + 전체 완료 시 자동 발송

### 즉시 개선 가능한 병목
`prep_blendswap_pairs.py` 가 `CPUExecutionProvider` 로 검출한다. **복사본을 만들어
`CUDAExecutionProvider` 로 바꾸면** BlendSwap 준비가 2~3시간으로 준다(현재 GPU 0% 유휴).
원본 러너는 수정 금지 — 복사본을 쓴다.

---

## 4. 남은 단계와 비용

```
A1  256 × SimSwap/BlendSwap/InstantID     진행 중     ~13시간(GPU 검출로 바꾸면 ~4시간)
A2  256 × DiffFace/DiffSwap/UniFace       🚫 막힘     가중치 없음
B   256 × CMUA 10종                       미착수      보호본 생성 + 스왑 ~15시간
E   1024 clean 보충 (86장 × 10모델)        미착수      ~7시간
D   1024 → 정본 200 확장 (103장 × 5기법)   미착수      ~40시간
C   1024 × FaceShield ε12 10종            미결정      ~16시간
```

**순서는 사용자가 "256 먼저, 그다음 1024" 로 확정했다.**
→ A1 → B → (A2 가중치 확보 시) → E → D → C

**[E] 를 [D] 보다 먼저** 하라. 1024 clean 의 모델별 유효율을 알아야 [D] 40시간의
규모를 정할 수 있다. 256 에서 klein4b 가 99/200 이었듯, 1024 도 비슷하면
40시간을 쓰고도 n=100 을 얻는다.

---

## 5. A2 블로커 — 가중치 없음

코드는 git 에서 복구했으나(아래) **체크포인트가 없다.**
```
모델        코드    가중치                     conda env
SimSwap     ✅     1.1G DF_RAP/SimSwap/       simswap     ✅ 동작 확인
BlendFace   ✅     3.4G BlendFace/checkpoints blendface   ⚠ tqdm 없음(2.1 참조)
InstantID   ✅     HF 캐시 4.0G               instantid   미검증
DiffSwap    ✅     ❌ (Blackwell 캐시 12K 껍데기) diffswap
DiffFace    ✅     ❌                          DiffFace
UniFace     코드만  ❌                          —
```
`bench_m15/` 에 이 모델들의 1024 스왑이 200장씩 남아 있으므로 **과거엔 돌았다.**
가중치 출처를 사용자에게 확인할 것.

### 복구 이력 (이 브랜치에서 한 일)
git HEAD 에 남아 있던 저장소를 작업트리로 복구했다.
```
Prevention/DiffFace     67 파일   4.8M   (git checkout)
Prevention/DiffSwap    176 파일    19M   (git archive | tar -x, 순수 추가)
Prevention/InstantID    50 파일   106M   (동)
Prevention/IP-Adapter   59 파일    96M   (동)
```

---

## 6. 러너 사용법

위치 `/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/`

```
swap_simswap_pair.py     env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]   env=simswap
swap_instantid_pair.py   env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]   env=instantid
swap_blendswap_pair.py   env: STAGE, OUT                           env=blendface
  └ 선행: prep_blendswap_pairs.py (PAIRS_CSV, STAGE, [SRC_OVERRIDE_DIR])
          ※ blendface env 에 tqdm 이 없어 instantid env 로 돌린다
klein_swap_pair.py       env: PAIRS_CSV, OUT   KLEIN_SIZE=9b|4b    Blackwell
qwen_batch_lora_pair.py  env: PAIRS_CSV, OUT, QWEN_MODEL, BFS_LORA  Blackwell
```

### 함정
- `${VAR:+NAME=val} cmd` 는 **대입문이 아니라 명령어로 취급**된다. `env NAME=val cmd` 를 쓸 것.
  (A1 1차 실행이 이것 때문에 전멸했다)
- `pgrep -f <패턴>` 은 **자기 명령문을 담은 셸을 잡는다.** 패턴을 대괄호로 가릴 것:
  `pgrep -f "attack_cw[_]unbounded"`. `pkill -f` 는 실행 중인 자기 셸까지 죽인다.
- 원격 백그라운드 런치 `ssh host "nohup cmd &"` 는 **반환되지 않는다.**
  `ssh -n host "... </dev/null > log 2>&1 & exit 0"` 를 쓸 것.

---

## 7. 자원

```
로컬      RTX A6000 48GB × 2 (GPU0, GPU1)
원격      Blackwell RTX PRO 6000 96GB   deepfake@BLACKWELL_HOST:2222
          ※ Max-Q 300W. 동시 실행해도 총 처리량이 안 는다(전력 상한).
          ※ Qwen 20B 는 Blackwell 전용(A6000 에 안 들어감)
```
**타인 작업이 GPU 를 쓰는 일이 잦다. 반드시 `nvidia-smi` 로 확인하고 남의 메모리를 밀지 말 것.**

메일: `tools/notify_mail_attach.py "<제목>" <본문파일|-> [첨부...]`
자격증명 `~/.config/exp256_smtp.json`, 수신 `<EMAIL>`

---

## 8. 주요 산출물

```
results/score200_256.md          256·200장 채점 (최신 핵심 결과)
results/BASELINE_INVENTORY.md    256/1024 자산 전수 정리
results/PLAN_fill_matrix.md      이 작업의 원 계획 + 결정 반영
results/bench1024_n112.md        1024 네이티브 n=112 벤치마크
results/cmp_1024_vs_baselines.md 1024 τ 격자 vs 베이스라인
results/prot_quality_N.md        보호본 품질 (N 병기)
results/grid_1024cmp/            육안 그리드 8종
```

---

## 9. 이어받을 때 첫 할 일

1. `cd /data2/deepfake/exp256/runs/a1_256gan && cat logs_driver.log` — A1 진행 확인
2. `nvidia-smi` — 타인 작업 확인
3. BlendSwap 준비가 아직이면 **GPU 검출 패치**(§3)를 먼저 넣어 시간을 줄인다
4. A1 완료 후 `score_200_256.py` 를 10모델로 확장해 채점
5. A2 가중치 출처를 사용자에게 확인
