# Qwen / FLUX 전체 버전 지도 (2026-11-20 조사)

조사 범위: HF 공식 조직 `Qwen`(Qwen-Image* 전부) + `black-forest-labs`(전부) = **54개 리포**.
판정 근거는 추측이 아니라 **safetensors 헤더 + 텐서값 비교**다. "동일"은 bf16 round-to-nearest-even
왕복까지 일치한다는 뜻(= 같은 가중치의 정밀도만 다른 사본).

---

## 1. VAE — 아키텍처(클래스) 4종 / 가중치 5종

| # | VAE 클래스 | z | 공간압축 | 가중치 크기 | 쓰는 리포 |
|---|---|---|---|---|---|
| **A** | `AutoencoderKLQwenImage` | 16 | 8× | 253,806,966 B (bf16) | Qwen-Image, Qwen-Image-2512, Qwen-Image-Edit, **Edit-2509**, **Edit-2511** |
| **E** | `AutoencoderKLQwenImage` (**A 와 같은 클래스, 다른 가중치**) | 16 | 8× | 253,817,336 B | Qwen-Image-Layered — conv_in/out 이 **RGBA 4채널**이고, 공유 191개 텐서도 **값이 다르다**(최대차 1.08) → **재학습된 별개 VAE** |
| **B** | `AutoencoderKLQwenImage21` | **64** | **16×** | 1,350,989,512 B (f32) | **Qwen-Image-2.1**, 2.1-Turbo(bf16 사본) |
| **C** | `AutoencoderKLFlux2` | 32 | 8× + 2×2 patch = **16×** | 168,120,878 B (bf16) | FLUX.2-dev(출처), **klein-4B**, **klein-9B**, klein-base-4B/9B, **flux-3-image-klein**, -base, FLUX.2-small-decoder(인코더만) |
| **D** | `AutoencoderKL` | 16 | 8× | 167,666,902 B (bf16) | FLUX.1-dev, -schnell, -Krea-dev, **-Kontext-dev**, -Fill-dev, -Canny-dev, -Depth-dev |

검증 세부:
- **A vs E 정정(11-20)**: 처음엔 모양만 보고 A 의 변종(A')으로 분류했으나, 공유 텐서 9개 표본을 값까지 비교하니 전부 다르다(quant_conv.bias 최대차 1.08, 반올림 수준의 1000배 이상). **Layered 는 별개 가중치다.** 모양 비교만으로 동일성을 주장하지 말 것.
- **A**: Edit/2509/2511 은 로컬 캐시에서 같은 blob(`0c8bc8b7…`). Qwen-Image-2512 는 원격 HTTP Range 로 크기·헤더·표본청크 3개 전부 일치.
- **B**: 2.1 vs Turbo 238/238 텐서 동일.
- **C**: **flux-3 VAE = FLUX.2 VAE, 251/251 텐서 동일**(flux-3 은 f32 사본). klein VAE config 의 `_name_or_path` = `FLUX.2-dev`. `FLUX.2-small-decoder` 는 인코더 106개가 같고 **디코더만 작다**(`decoder_block_out_channels [96,192,384,…]`) → FLUX.2 **인코더는 고정 자산**.
- **D**: 7개 전부 244 텐서 이름·모양 일치. dev/schnell/Krea/Kontext/Fill 은 완전 동일, Canny/Depth 만 bf16 ULP(3.3e-3) 차 → Canny/Depth 가 f32 원본이고 나머지가 bf16 반올림본으로 보인다.
- **C ↔ D 는 호환되지 않는다** (z 32 vs 16, patchify 유무). FLUX.1 을 비교군에 넣으면 VAE 항이 하나 더 필요하다.

---

## 2. 실제 합성 모델 (조건 이미지를 받는 것)

| 리포 | 파이프라인 | transformer | text/VL | VAE | 보유 |
|---|---|---|---|---|---|
| Qwen-Image | `QwenImagePipeline` | QwenImageTransformer2DModel | Qwen2.5-VL | A | . |
| Qwen-Image-2512 | `QwenImagePipeline` | 동일 | Qwen2.5-VL | A | . |
| Qwen-Image-Edit | `QwenImageEditPipeline` | 동일 | Qwen2.5-VL | A | **O** |
| **Qwen-Image-Edit-2509** | `QwenImageEditPlusPipeline` | 동일 | Qwen2.5-VL | A | **O** |
| **Qwen-Image-Edit-2511** | `QwenImageEditPlusPipeline` | 동일 | Qwen2.5-VL | A | **O** |
| Qwen-Image-Layered | `QwenImageLayeredPipeline` | 동일 | Qwen2.5-VL | **E** | . |
| **Qwen-Image-2.1** | `QwenImage21Pipeline` | QwenImage21Transformer2DModel | **Qwen3-VL** | **B** | **O** |
| Qwen-Image-2.1-Turbo | `QwenImage21Pipeline` | 동일 | Qwen3-VL | B | **O** |
| FLUX.2-dev | Flux2Pipeline | Flux2Transformer2DModel | Qwen3 (텍스트) | C | **gated 미수락** |
| **FLUX.2-klein-4B** | `Flux2KleinPipeline` (distilled) | Flux2Transformer2DModel | Qwen3ForCausalLM | C | **O** |
| **FLUX.2-klein-9B** | `Flux2KleinPipeline` (distilled) | 동일 | Qwen3ForCausalLM | C | **O** |
| FLUX.2-klein-base-4B | `Flux2KleinPipeline` (비증류) | 동일 | Qwen3ForCausalLM | C | . |
| FLUX.2-klein-base-9B | 동일 | 동일 | Qwen3ForCausalLM | C | **gated 미수락** |
| **flux-3-image-klein** | `Flux3DistilledModularPipeline` | Flux3Transformer2DModel | **Qwen3-VL (텍스트만)** | C | **O** |
| flux-3-image-klein-base | `Flux3ModularPipeline` | 동일 | Qwen3-VL (텍스트만) | C | **O** |
| FLUX.1-Kontext-dev | `FluxKontextPipeline` | FluxTransformer2DModel | CLIP + T5 | D | **O** |
| FLUX.1-dev / -schnell / -Krea-dev | FluxPipeline | 동일 | CLIP + T5 | D | . |
| FLUX.1-Fill-dev | FluxFillPipeline | 동일 | CLIP + T5 | D | . |
| FLUX.1-Canny-dev / -Depth-dev | FluxControlPipeline | 동일 | CLIP + T5 | D | . |
| FLUX.1-Redux-dev | FluxPriorReduxPipeline | — (어댑터) | SigLIP | — | . |

**굵은 것 6개가 사용자 라인업**이다. 그 6개가 쓰는 VAE 는 **A, B, C 세 개뿐**.

---

## 3. 합성 모델이 아닌 것 (VAE 없음 — 비교군 후보 아님)

| 분류 | 리포 |
|---|---|
| 프롬프트 인핸서 LLM | `Qwen-Image-2.1-PE-T2I`, `-PE-I2I` (4샤드 LLM), `flux-3-image-klein-pup` (Qwen3.5-9B, 보유) |
| 평가용 심판 모델 | `Qwen-Image-Bench` (2샤드 VLM) |
| 로보틱스 (이미지 생성 아님) | `flux-3-action-base`, `-so101`, `-droid` |
| 디코더 교체본 | `FLUX.2-small-decoder` (**인코더는 C 와 동일**, 디코더만 축소) |
| LoRA 어댑터 | `FLUX.1-Canny-dev-lora`, `FLUX.1-Depth-dev-lora` |
| ONNX 내보내기 | `FLUX.1-{dev,schnell,Canny-dev,Depth-dev,Kontext-dev}-onnx` |
| 양자화본 (가중치만, 구조 동일) | `FLUX.2-klein-{4b,9b,base-4b,base-9b}-{fp8,nvfp4}`, `FLUX.2-klein-9b-kv{,-fp8}`, `FLUX.2-dev-NVFP4`, `FLUX.1-dev-{FP8,NVFP4}`, `FLUX.1-Kontext-dev-NVFP4` |
| 리팩 | `flux-3-image-klein-comfy` (ComfyUI 단일파일) |
| 무관 | `hf-spaces-moderation-client` |

---

## 4. gated 상태 (계정 Fate0527 기준)

`gated=auto` = 리포 페이지에서 라이선스 동의 클릭 1회 필요. 계정별로 기록된다.

- **수락됨**: FLUX.1 전 계열, FLUX.2-klein-4B/9B/base-4B, flux-3-image-klein/-base/-pup
- **미수락 → 403**: **`FLUX.2-dev`**, **`FLUX.2-klein-base-9B`**, 그 외 양자화본 다수, `flux-3-image-klein-comfy`, `flux-3-action-*`
- Qwen 쪽은 전부 비-gated

FLUX.2-dev / klein-base-9B 가 필요하면 해당 리포 페이지에서 **Fate0527 계정으로 직접 동의**해야 한다
(대리 수락은 하지 않았다). 다만 두 리포의 **VAE 는 이미 C 와 동일함이 확인**되므로, 공격면 확장
목적이라면 받을 이유가 없다.

---

## 5. 요약 — 공격면 관점

1. 라인업 6종을 전부 덮는 데 필요한 VAE 항은 **정확히 3개** (A, B, C). 전체 가중치는 5종(A·E·B·C·D)이고 클래스는 4종.
2. **C 하나로 FLUX 쪽 3종(klein2-4b, klein2-9b, klein3) + base 변종 + FLUX.2-dev 가 모두 화이트박스.** 전이 문제가 아니다.
3. 현행 공격이 쓰는 VAE 는 A → Edit/2509/2511/Qwen-Image/2512 에 화이트박스, **2.1 에는 전혀 안 닿는다.**
4. FLUX.1(Kontext 포함)은 **D**로 별개. 라인업을 FLUX.1 까지 넓히면 항이 4개, Layered 까지 넓히면 5개가 된다.
5. 새 버전이 나와도 **VAE 크기(바이트)만 보면 기존 군에 속하는지 즉시 판정**된다. 위 표의 크기를 기준값으로 쓸 것.
