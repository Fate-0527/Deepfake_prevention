# newgen — 최신 생성 모델 셋업 (Qwen-Image 2.1 / FLUX 3 Image Klein)

설치일 2026-11-18. 비교군 확장을 위한 셋업이며, **아직 본실험 자산이 아니다.**

## 환경

| | 값 |
|---|---|
| 경로 | `/data2/cache/pipeline/envs/venv_qwen21_flux3` |
| 만든 법 | Blackwell 의 같은 이름 env 를 freeze 그대로 복제 (`setup_a6000_env.sh`) |
| diffusers | **0.42.1** (Blackwell 과 동일. 엔진 의존성 때문에 버전을 맞춘다) |
| python / torch / transformers | 3.12.16 / 2.11.0+cu128 / 5.22.2 |
| 활성화 | `conda activate venv_qwen21_flux3` (A6000·Blackwell 양쪽 같은 구문) |

> 2026-11-20: 처음 만든 `newgen43`(0.43.0) 은 **폐기**했다. 정본은 위의 `venv_qwen21_flux3`.

**기존 환경은 하나도 건드리지 않았다.** 설치 직후 확인:
`qwen-edit-clone` 0.42.1, `qwen2511` 0.40.0, Blackwell `protect_image` 0.39.0 — 전부 그대로.
본실험(qwen2509/2511, klein4b/9b)은 종전 환경에서 계속 돌아간다.

## diffusers 0.42.1/0.43.0 에 실제로 들어있는 것 (슬라이드 대조 — 전부 일치)

Qwen-Image 2.1
- 일반 파이프라인 `pipelines/qwenimage21/pipeline_qwenimage21.py` → `QwenImage21Pipeline`
- 모듈형 `modular_pipelines/qwenimage21/` (일반 + `_turbo`)
- `models/transformers/transformer_qwenimage21.py`
- **새 VAE** `models/autoencoders/autoencoder_kl_qwenimage21.py` → `AutoencoderKLQwenImage21`

FLUX 3 Image Klein
- 모듈형 `modular_pipelines/flux3/` (`modular_blocks_flux3.py` base, `_distilled.py`, `prompt_upsampler.py`)
- `models/transformers/transformer_flux3.py` → `Flux3Transformer2DModel`
- **`pipelines/flux3/` 는 없다** — 모듈형 파이프라인으로만 실행. 슬라이드 주장대로다.

## 가중치

| 키 | 저장소 | 크기 | 상태 |
|---|---|---|---|
| `qwen21` | `Qwen/Qwen-Image-2.1` | 30.9 GiB | 받음 |
| `qwen21turbo` | `Qwen/Qwen-Image-2.1-Turbo` | 30.3 GiB | 받음 |
| `klein3pup` | `black-forest-labs/flux-3-image-klein-pup` | 17.5 GiB | 받음 |
| `klein3` | `black-forest-labs/flux-3-image-klein` (distilled) | 40.3 → ~19 GiB | **gated 차단** |
| `klein3base` | `black-forest-labs/flux-3-image-klein-base` | 40.3 → ~19 GiB | **gated 차단** |

`python download_models.py [키 ...]` (인자 없으면 전부).
Klein 두 개는 원본 BFL 체크포인트(`model.safetensors`, `ae.safetensors`)와 양자화 변형
(`variants/fp8r`, `nvfp4`)을 제외해 절반만 받는다 — 모듈형 파이프라인은 `transformer/`,
`text_encoder/`, `vae/`, `modular_model_index.json` 만 쓴다.

### gated 해제 방법 (사람 손 필요)
`flux-3-image-klein` / `-base` 는 라이선스 동의가 선행돼야 한다. 토큰(계정 `Gnakhs`)으로
메타데이터는 보이지만 파일 다운로드는 403 이다. 각 모델 페이지에서 약관에 동의한 뒤
`python download_models.py klein3 klein3base` 를 다시 돌리면 된다.

## 러너

`runners/` 아래. **기존 `tools/remote_swap` 과 env 규약이 같다**
(`PAIRS_CSV`, `OUT`, `SRC_OVERRIDE_DIR`) — 채점·그리드 도구에 그대로 꽂힌다.
`pairs_util` 도 `remote_swap` 것을 그대로 import 해 복사본을 만들지 않았다.

```bash
PY=/data2/cache/pipeline/envs/venv_qwen21_flux3/bin/python

# Qwen-Image 2.1
PAIRS_CSV=/data2/deepfake/exp256/csv/clean_celeba.csv \
OUT=/data2/deepfake/exp256/swaps/celeba/clean/qwen21 \
$PY runners/qwen21_swap_pair.py

# 보호본으로 돌릴 때
SRC_OVERRIDE_DIR=/data2/deepfake/exp256/prot/celeba/o800e8 \
OUT=/data2/deepfake/exp256/swaps/celeba/o800e8/qwen21 ... (동일)

# 터보
QWEN21_MODEL=Qwen/Qwen-Image-2.1-Turbo QWEN21_STEPS=8 ... $PY runners/qwen21_swap_pair.py

# FLUX 3 Klein (gated 해제 후)
FLUX3_VARIANT=distilled $PY runners/flux3_swap_pair.py
```

env 조절: `QWEN21_MODEL/STEPS/CFG/RES`, `FLUX3_VARIANT/STEPS/SIZE`.

## 비교할 때 반드시 병기할 것

1. **BFS head-swap LoRA 가 없다.** qwen2509/2511·klein4b/9b 는 `Alissonerdx/BFS-Best-Face-Swap`
   LoRA 를 얹고 돌린다. 2.1 과 FLUX 3 에는 대응 LoRA 가 없어 **프롬프트만의 제로샷 헤드스왑**이다.
   헤드스왑 품질이 낮게 나오면 모델 세대 차이가 아니라 LoRA 유무일 수 있다. 같은 표에 넣지 말 것.
2. Qwen 2.1 은 **무가이던스 샘플링이 기본**(`true_cfg_scale=1.0`). 2511 은 4.0 으로 돌렸다.
3. 프롬프트는 기존 러너와 글자 그대로 동일하게 맞춰 두었다.

## 공격 표면 메모

Qwen 2.1 도 **이중 인코딩을 유지**한다. `QwenImage21Pipeline.__call__` docstring:
> condition images ... are encoded by **the text encoder as vision context** and by **the VAE into
> latent tokens prepended to the noise**

즉 [[qwen-klein-conditioning-paths]] 의 분석(VL semantic + VAE reconstructive 2경로)이 2.1 에도
그대로 적용된다. 다만 **VAE 가 새 모델**(`AutoencoderKLQwenImage21`)이라, 현행 공격이 쓰는
`AutoencoderKLQwenImage`(Edit-2511) 와 같은 잠재 공간인지는 **미확인**이다. 전이 실험 전에
두 VAE 의 잠재 호환성부터 재야 한다.

---

## LoRA 토글 (2026-11-18 추가)

`pipe.set_progress_bar_config(disable=True)` 는 **tqdm 진행바 설정**이다
(구현: `self._progress_bar_config = kwargs`). **LoRA 와 아무 상관이 없다.**
한 줄에 붙어 있을 뿐 서로 다른 두 문장이다.

LoRA 제어는 이쪽이다. `QwenImageEditPlusPipeline`·`Flux2KleinPipeline` 둘 다 보유 확인:

| 하려는 일 | 호출 |
|---|---|
| 세기 조절 | `pipe.set_adapters('bfs', 0.5)` ← `set_adapters` 의 두 번째 인자 |
| 임시로 끄기 | `pipe.disable_lora()` / 되살리기 `pipe.enable_lora()` |
| 완전히 떼기 | `pipe.unload_lora_weights()` |
| **가장 깨끗한 no-LoRA** | `load_lora_weights` 를 **아예 호출하지 않는다** |

### 토글 러너
`runners/qwen_edit_lora_toggle.py`, `runners/klein_lora_toggle.py`.
`remote_swap` 정본을 **수정하지 않고** 복제해 env 토글만 더한 변형이다
(정본 md5: qwen `207b0ccfc35c2398ff7176d67da6d54b`, klein `ffb5153099f468f66c81de5145777798`).

```bash
# 정본과 동일 동작 (기본값)
USE_LORA=1 ... $PY runners/qwen_edit_lora_toggle.py
# no-LoRA 대조군 — 신모델(2.1 / FLUX 3)과 공정 비교용
USE_LORA=0 ... $PY runners/klein_lora_toggle.py
```

**이게 왜 중요한가**: Qwen-Image 2.1 과 FLUX 3 에는 BFS LoRA 가 없다. 현행 모델을
LoRA 켠 채로 비교하면 세대 차이가 아니라 LoRA 유무를 재게 된다. `USE_LORA=0` 으로
qwen2509/2511·klein4b/9b 의 no-LoRA 대조군을 만들어야 같은 표에 넣을 수 있다.

## HF 토큰
gated 저장소(FLUX 3)는 계정 `Fate0527` 토큰이 필요하다. `~/.config/exp256_hf_token` (chmod 600).
사용법은 `HF_TOKEN=$(cat ~/.config/exp256_hf_token) python download_models.py ...`.
기존 `~/.cache/huggingface/token`(계정 Gnakhs)은 덮지 않았다.
