# no_prompt_image_edit — DiffFace · DiffSwap 실행용 수정본

DiffFace·DiffSwap 원본 코드는 이미 이 저장소의 `Prevention/DiffFace/`, `Prevention/DiffSwap/` 에 있다.
이 폴더에는 그 위에 **직접 고친 파일과 원본 대비 패치만** 둔다. 서버에서는 원본 저장소 전체를 clone 한 뒤
아래 파일을 덮어쓴 상태로 쓰고 있다.

| 모델 | 원본 저장소 | 기준 커밋 | 고친 파일 | 패치 |
|---|---|---|---|---|
| DiffFace | https://github.com/hxngiee/DiffFace | `b7bef83` | `models/guided_diffusion/gaussian_diffusion.py`, `optimization/image_editor.py` | `DiffFace/patches/ours_vs_upstream_b7bef83.patch` |
| DiffSwap | https://github.com/wl-zhao/DiffSwap | `c316952` | `pipeline.py`, `ldm/data/portrait.py`, `utils/portrait.py`, 새 파일 `fill_mtcnn_scrfd.py` | `DiffSwap/patches/ours_vs_upstream_c316952.patch` |

## 무엇을 고쳤나

**DiffFace**
- 최신 PyTorch 에서 `Arcface.tar` 를 불러올 때 SGD 옵티마이저 상태 복원이 실패하는 문제를 우회(`SGD.__setstate__` 임시 패치).
- `face_alignment.LandmarksType._2D` → `TWO_D` (라이브러리 버전 변경 대응).
- 생성 알고리즘·가이던스는 그대로다.

**DiffSwap**
- `DIFFSWAP_PAIRED=1`: 소스·타깃을 파일명 기준 1:1 로 짝짓는다. 원본은 모든 소스 × 모든 타깃 조합을 만든다.
- 얼굴 검출 보강: dlib HOG 가 실패하면 CLAHE·히스토그램 평활화로 다시 시도하고, 그래도 실패하면 미리 뽑은
  SCRFD 박스(`DIFFSWAP_BBOX_JSON`)를 쓴다. `fill_mtcnn_scrfd.py` 는 MTCNN 이 놓친 항목을 SCRFD 5점으로 채운다.
  정렬 수식·스왑 네트워크는 건드리지 않았다.
- `DIFFSWAP_GPU`, `DIFFSWAP_SEED` 환경변수로 GPU·시드 지정.

## 서버에서 쓰는 법

- 경로: `/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/{DiffFace,DiffSwap}`
  (가중치 `checkpoints/` 는 저장소에 없음 — 각 원본 README 의 다운로드 안내를 따른다)
- 환경: DiffFace `~/miniforge3/envs/DiffFace`, DiffSwap `~/miniforge3/envs/diffswap_env`
  (MTCNN 보강용 insightface 는 `~/miniforge3/envs/blendface`)
- 실행기: `Prevention/swap_runners/swap_dfface_pair.sh` (DiffFace, 시드 404),
  `Prevention/exp256/06_bench_matrix_256/runs/a2_256diff/driver_diffswap.sh` (DiffSwap 9조건 × 200장)

```bash
# DiffSwap 1:1 쌍 모드 (작업 디렉터리에 data/portrait_jpg/{source,target}/<id>.png 를 둔 상태)
DIFFSWAP_PAIRED=1 DIFFSWAP_GPU=0 DIFFSWAP_SEED=0 \
  ~/miniforge3/envs/diffswap_env/bin/python pipeline.py
```

## 주의

- DiffSwap 원본 동작: 얼굴 임베더가 `z_src = roll(z, 1, 0)` 로 **배치 이웃의 타깃 잠재**를 쓴다.
  조건 간 비교를 하려면 데이터셋(정렬된 쌍 목록)을 조건마다 같게 유지해야 한다.
- DiffSwap 은 256 CelebA-HQ 200쌍 중 138쌍에서 원본 합성부터 소스 신원을 담지 못했다(유효성 검사 탈락).
