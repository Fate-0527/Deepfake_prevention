# Ablation Plan: 멀티이미지 편집모델의 "외형(VAE) 채널"이 범용 방어 표면인가?

> 목표: Qwen-Image-Edit에서 발견한 **"얼굴 정체성 = VAE(외형) 채널, 이 채널을 교란하면 face-swap이 무력화된다"**
> 는 결론이 **VAE/외형 인코더를 쓰는 다른 멀티이미지 편집·합성 모델 전반에 성립하는 보편 원리인지**를,
> gradient-free 채널 ablation으로 교차 검증한다.

---

## 0. 배경 — Qwen에서 이미 확립된 것 (출발점)

두 **층위를 반드시 구분**한다 (이 프로젝트에서 뼈아프게 배운 교훈):

| 층위 | 무엇 | Qwen 결과 |
|---|---|---|
| **(A) 진단 (ablation)** | 소스를 한 채널에서 타겟으로 **100% 치환** → 어느 채널이 정체성을 나르나 인과 규명 | **얼굴=VAE 채널** (VAE 치환 시 얼굴이 타겟으로; VLM 치환 시 옷만 타겟) |
| **(B) 공격 (bounded CW)** | 그 채널을 **비가시 노이즈(ε)로 교란** → 실제 보호 | **untargeted VAE 교란만 작동**(ISM 0.57→0.39, 딴사람). "출력=소스/타겟" targeted는 예산부족으로 실패 |

**핵심 원칙(이 계획의 토대):**
1. **인과 경로 원칙** — 공격/진단은 **파이프라인이 실제 소비하는 표현**을 겨냥해야 한다. (Qwen은 glintr100을 안 쓰므로 ArcFace 공격 무의미; InstantID는 face-crop만 읽음.)
2. **100% 치환(진단) ≠ bounded 노이즈(공격)** — ablation이 뒤집혔다고 노이즈로 재현되는 건 아니다.
3. 측정 모델(ArcFace/ISM)은 **평가용일 뿐** 대상 파이프라인 밖일 수 있다.

본 계획은 우선 **(A) 진단의 범용성**에 집중한다: "VAE/외형 채널이 정체성을 나르는가"를 여러 모델에서 확인. (B) 공격 범용성은 그 다음 단계.

---

## 1. 핵심 가설

- **H1 (진단)**: 이미지 조건부 편집모델에서 **외형/픽셀-잠재 채널**(VAE latent 또는 그 등가물)이 **얼굴 정체성의 주 운반체**이고, **의미 채널**(VLM/CLIP/텍스트 융합 토큰)은 의상·스타일·맥락을 담당한다.
- **H2 (공격)**: H1이 성립하는 모델에서는 **외형 채널을 untargeted로 교란**하면 face-swap 출력의 신원이 무너진다(딴사람).
- **H0 (반증 가능성)**: 일부 아키텍처(AR/ViT 기반)는 외형·의미가 **분리되지 않아** 채널 ablation이 깔끔히 안 될 수 있다 → 그 경계 자체가 결과.

---

## 2. 범용 채널 Ablation 프로토콜 (모델 무관 6단계)

각 대상 모델에 대해 동일 절차:

1. **채널 식별**: 소스 이미지가 들어가는 조건부 경로를 모두 나열 → (a) 외형/픽셀-잠재 경로(VAE/ViT patch), (b) 의미/융합 경로(MLLM/CLIP/텍스트-이미지 fusion). 코드에서 각 경로의 입력 함수를 찾는다.
2. **치환자 준비**: 소스 슬롯에 넣을 **타겟 내용(타겟을 소스 지오메트리로 리사이즈)** — 토큰 수 일치 필수(안 맞으면 시퀀스 길이 에러; Qwen에서 확인).
3. **몽키패치**: 각 경로의 입력 함수를 래핑해 소스→치환자로 바꾸는 스위치 설치(원본 함수는 그대로 호출, 입력만 교체).
4. **3-조건 실행** (동일 시드/프롬프트/스텝):
   - baseline: 모든 채널 소스
   - no_APPEARANCE: 외형 채널만 타겟
   - no_SEMANTIC: 의미 채널만 타겟
5. **판정**: 각 출력에 대해 **ISM(vs 소스 / vs 타겟)** + FDFR + 육안. 얼굴이 타겟으로 넘어간 채널 = 정체성 운반체.
6. **(선택) 공격 검증**: 식별된 채널에 bounded CW(untargeted) → 실제 출력 ISM 하락 확인.

> 참조 구현: `qwen_edit_attack/eval/channel_ablation.py` (Qwen용). 다른 모델은 1·2·3단계만 모델별로 갈아끼우면 된다.

---

## 3. 대상 모델별 채널 지도 & ablation 방법

| 모델 | 아키텍처 | 외형 채널 (ablate 대상 A) | 의미 채널 (대상 B) | ablation 난이도 |
|---|---|---|---|---|
| **Qwen-Image-Edit** ✅완료 | MMDiT + Qwen2.5-VL | **VAE latent** (`prepare_latents`) | VLM fused (`encode_prompt`) | 완료 — 얼굴=VAE |
| **FLUX.1 Kontext** | DiT, 시퀀스 concat | **VAE latent** (concat 토큰) | T5/CLIP 텍스트 | 낮음 (VAE 있음, diffusers) → **우선순위 1** |
| **OmniGen2** | AR + diffusion transformer | **VAE latent** + MLLM hidden | 디커플드 토크나이저 | 중 (경로 분리 필요) |
| **Query-Kontext** | MLLM + MMDiT | VAE + kontext query 토큰 | MLLM/sRoPE 좌표 | 중 |
| **SEED-X** | MLLM + SDXL decoder | **ViT patch 토큰** (VAE 아님!) | MLLM | 중 (외형=ViT로 대체 해석) |
| **Emu2** | 초대형 AR | in-context 시퀀스 (분리 약함) | 통합 | 높음 (외형/의미 미분리 가능성 → H0 검증대상) |

- **VAE를 쓰는 모델**(Qwen, FLUX-Kontext, OmniGen2, Query-Kontext): H1 직접 검증 가능.
- **ViT/AR 기반**(SEED-X, Emu2): "외형 채널"을 ViT patch 토큰/in-context 이미지 토큰으로 **재해석**해 같은 프로토콜 적용 → H1의 경계 확인.

---

## 4. 평가 지표

| 지표 | 도구 | 목적 |
|---|---|---|
| ISM vs 소스 | ArcFace(antelopev2) cos | 정체성이 소스에서 빠졌나 |
| ISM vs 타겟 | 동일 | 얼굴이 타겟으로 넘어갔나 (채널 판정 핵심) |
| FDFR | RetinaFace 검출 실패율 | 얼굴 붕괴 여부 |
| 육안 그리드 | matplotlib (cmp_ablation 형식) | 정성 확인 |

> 주의: ISM 측정 모델은 **평가용**이며 대상 파이프라인과 무관해야 공정(인과 경로 원칙). 측정은 항상 **실제 출력 이미지**에서.

---

## 5. 실행 가능성 & 우선순위 (환경 현황 반영)

현재 셋업: **Qwen만 완료**(env `protect_image`/`qwen-edit`). 나머지는 미설치.

1. **Qwen** — ✅ 완료 (기준점).
2. **FLUX.1 Kontext** — diffusers `FluxKontextPipeline`로 접근 용이, VAE 명확 → **다음 타깃**. (가중치 다운로드 필요)
3. **OmniGen2** — 공식 repo/가중치 셋업 필요, 경로 분리 코드 분석.
4. **SEED-X / Query-Kontext** — repo 셋업 + ViT/쿼리 경로 해석.
5. **Emu2** — 초대형, 미분리 가능성 → 시간 여유 시 H0 검증용.

> GPU 제약: **GPU 0·1 모두 사용 가능**(96GB). 단 다른 작업이 메모리를 쓰고 있는 GPU는 건드리지 않음(nvidia-smi로 사전 확인). 대형 모델은 두 GPU 샤딩 또는 staging/offload(Qwen에서 확립한 방식 재사용).

---

## 6. 마일스톤

- **M1**: FLUX-Kontext 셋업 + channel_ablation 포팅 → 얼굴=VAE 여부 확인. (H1 2번째 증거)
- **M2**: OmniGen2 추가 → VAE 채널 원리 3모델 교차 확인.
- **M3**: SEED-X(ViT) 추가 → "외형 채널"이 VAE 아닌 ViT여도 성립하는지 (원리 일반화 vs 경계).
- **M4**: 종합 표/그림 — "외형 채널 = 얼굴 정체성"의 모델 간 보편성 정리.
- **M5(선택)**: 각 모델에서 bounded CW(untargeted) 공격 → 방어 전이성(H2).

---

## 7. 주의 / 리스크 (하드-won 교훈)

- **진단과 공격을 섞지 말 것**: ablation(100% 치환)이 뒤집혀도 그게 "노이즈로 보호된다"는 뜻이 아니다. M1~M4는 진단, M5만 공격.
- **토큰 수 일치**: 치환자는 소스 지오메트리로. 안 그러면 transformer 시퀀스 길이 에러.
- **인과 경로**: 각 모델이 소스를 **실제로 소비하는** 표현만 ablate. 측정 모델(ArcFace)은 절대 대상 파이프라인에 없어야 공정.
- **미분리 아키텍처(H0)**: Emu2류에서 채널이 안 갈리면 그 자체가 결과("이 계열은 외형/의미 분리 불가") — 실패가 아니라 경계 규명.
- **재현성**: 시드/프롬프트/스텝 고정, 모델별로 동일 소스·타겟 페어 사용.

---

## 8. 디렉토리 제안

```
Prevention/
├── ablation_plan.md                 # 본 문서
├── qwen_edit_attack/eval/channel_ablation.py   # Qwen 레퍼런스 구현
└── cross_model_ablation/            # (신규) 모델별 ablation
    ├── flux_kontext_ablation.py
    ├── omnigen2_ablation.py
    ├── seedx_ablation.py
    └── results/                     # 모델별 cmp_ablation 그림 + ISM 표
```
