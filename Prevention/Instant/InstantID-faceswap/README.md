# InstantID-faceswap — C&W 보호 섭동 첫 실험 (2026-06-30 ~ 07-01)

InstantID 기반 얼굴 교체에서 **소스 얼굴에 보호 섭동을 넣어 신원 전달을 막는** 첫 실험이다.
원본 저장소 https://github.com/nosiu/InstantID-faceswap (커밋 `b8002bb`) 위에 아래 파일을 추가했다.
원본 코드 전체는 올리지 않았다 — 원본을 clone 한 뒤 이 폴더의 파일을 덮어쓰면 된다.

## 파일

| 파일 | 역할 |
|---|---|
| `plan.md` | 실험 계획서 — 위협 모델, InstantID 데이터 흐름 분석, C&W 설계, 단계 계획 |
| `differentiable_arcface.py` | 파이프라인이 쓰는 `antelopev2/glintr100.onnx` 를 `onnx2torch` 로 변환한 미분 가능 ArcFace (원 임베딩과 cos 0.999999) |
| `cw_optimizer.py` | `CWProtector` — tanh 재매개화 + 코사인 마진 손실 + L2 페널티 + c 이진탐색 |
| `compare_protection.py` | 원본 소스 vs 보호 소스로 같은 타깃에 스왑해 ISM 비교 |
| `whole_vs_face_exp.py` | 섭동을 얼굴 영역에만 vs 이미지 전체에 넣는 비교 |
| `attack/` | 정렬 디버그, 임베딩 일치 검증 |
| `instantid_*.py`, `swap_instantid_unified.py` | 8월 벤치마크에서 InstantID 를 스왑 모델로 돌린 실행기 |
| `faceswap.py`, `pipeline_stable_diffusion_xl_instantid_inpaint.py` | 원본 수정본(경로, diffusers 0.25.1 호환). 차이는 `patches/` |

## 핵심 결정

- InstantID faceswap 에서 소스 이미지는 **ArcFace 임베딩으로만** 쓰인다(keypoint 는 타깃 포즈 이미지에서 나옴).
  그래서 인식 단계만 미분 가능하면 된다.
- 검출·랜드마크는 원본 InsightFace ONNX 를 그대로 쓰고(깨끗한 소스에서 1회), 정렬은 고정 유사변환 + `grid_sample` 로 대체.
- 깨끗한 점에서 cos(E_adv, E_clean)=1 은 기울기 평탄면이라 C&W 는 무작위 초기화(`rand_init`)가 필요하다.

## 결과

- 스모크 테스트: 80스텝, L∞ 7.3/255 → InsightFace 재검출 기준 cos 0.9963 → 0.6093.
- 참고로 11월 exp256 T5 실험(`Prevention/exp256/07_vae_attack_variants/`)에서는 InstantID 가 받는 antelopev2 임베딩의 cos(소스, 보호본)가 평균 0.375 까지 떨어지고 합성의 cos 도 0.617 → 0.207 로
  떨어졌지만, **눈으로 보면 같은 사람**이었다. 인식기 점수 하락이 곧 지각되는 신원 교란은 아니다.

## 서버에서 쓰는 법

- 경로: `/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap`
- 환경: `/data2/cache/pipeline/envs/instantid_faceswap/bin/python` (torch 2.0.0+cu117)
- 가중치: `checkpoints/`, `models/antelopev2/` (저장소에 없음)

```bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
/data2/cache/pipeline/envs/instantid_faceswap/bin/python compare_protection.py
# → output/source_protected.png, output/swap_clean.png, output/swap_protected.png
```
