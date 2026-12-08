# baselines — 외부 저장소 목록과 우리가 고친 부분

비교 방어 기법, 얼굴 교체 모델, 이미지 편집 모델은 모두 원본 저장소를 서버에 clone 해서 썼다.
원본 코드 전체는 이 저장소에 올리지 않고, **원본 주소·커밋과 우리가 고치거나 추가한 파일만** 남긴다.
재현하려면 아래 커밋으로 clone 한 뒤 `patches/<이름>.patch` 를 적용하고(`git apply`), 이 폴더의 같은 이름 하위 폴더 파일을 덮어쓴다.
가중치는 각 원본 README 의 안내를 따른다. 서버 위치는 전부 `/data2/deepfake/DeepFake_Prevention/Prevention/<폴더>` 이다.

## 비교 방어 기법 (보호 섭동)

| 이름 | 서버 폴더 | 원본 | 커밋 | 우리 변경 |
|---|---|---|---|---|
| Anti-Forgery | `AntiForgery` | https://github.com/AbstractTeen/AntiForgery | `e66f0be` | 없음 |
| CMUA-Watermark | `CMUA` | https://github.com/VDIGPKU/CMUA-Watermark | `1516ed8` | 없음 (256 실행기는 `exp256/06_bench_matrix_256/scripts/prot_cmua256.py`) |
| DF-RAP | `DF_RAP` | https://github.com/ZOMIN28/DF_RAP | `14eb38f` | `patches/DF_RAP.patch`, `DF_RAP/df_rap_protect.py`(보호본 생성), `DF_RAP/SimSwap/models/arcface_models.py` |
| TAFIM | `TAFIM` | https://github.com/shivangi-aneja/TAFIM | `b4e4751` | `patches/TAFIM.patch`, `TAFIM/prep_celebahq.py`, `TAFIM/protect_tafim.py` |
| Initiative Defense | `InitiativeDefense` | https://github.com/shikiw/initiative-defense-for-deepfake | `fd9a518` | 없음 |
| FaceShield (ICCV'25) | `iccv25_faceshield` | https://github.com/kuai-lab/iccv25_faceshield | `c833f37` | `iccv25_faceshield/run_fs_one.sh` |
| PhotoGuard | `qwen_edit_attack/photoguard` | https://github.com/madrylab/photoguard | `686bea7` | 없음 |

TAFIM 은 결국 비교군에서 뺐다. TAFIM 은 신원 공여 소스가 아니라 캔버스(타깃) 이미지를 보호하는 기법이라
우리 위협 모델(소스 보호)과 맞지 않는다.

## 얼굴 교체 모델

이미 이 저장소에 원본이 있는 것: `Prevention/SimSwap`, `Prevention/DiffSwap`, `Prevention/DiffFace`,
`Prevention/InstantID`, `Prevention/IP-Adapter`, `Prevention/facefusion`.
(DiffFace·DiffSwap·InstantID-faceswap 수정본은 `../no_prompt_image_edit/`, `../Instant/InstantID-faceswap/` 참고.)

| 이름 | 서버 폴더 | 원본 | 커밋 | 우리 변경 |
|---|---|---|---|---|
| GHOST | `Ghost` | https://github.com/ai-forever/ghost | `44e58aa` | 없음 |
| BlendFace (BlendSwap) | `BlendFace` | https://github.com/mapooon/BlendFace | `0203d91` | 없음 |
| InfoSwap | `InfoSwap` | https://github.com/GGGHSL/InfoSwap-master | `0484ef5` | 없음 |
| REFace | `REFace` | https://github.com/Sanoojan/REFace | `f73bd8d` | 없음 |
| Face-Adapter | `Face-Adapter` | https://github.com/FaceAdapter/Face-Adapter | `6e31388` | `patches/Face-Adapter.patch` |
| E4S | `e4s` | https://github.com/e4s2022/e4s | `d30bdc7` | 없음 |
| HifiFace | `hififace` | https://github.com/mindslab-ai/hififace | `c92db89` | 없음 |
| InsightFace (inswapper, antelopev2) | `Instant/insightface` | https://github.com/deepinsight/insightface | `658b034` | 없음 |

각 모델을 돌린 실행기는 `../swap_runners/` 에 있다.

## 이미지 편집 모델 (채널 절제)

| 이름 | 서버 폴더 | 원본 | 커밋 | 우리 변경 |
|---|---|---|---|---|
| BAGEL | `BAGEL` | https://github.com/ByteDance-Seed/Bagel | `a2fa77d` | `../cross_model_ablation/from_BAGEL/bagel_ablation.py` |
| OmniGen2 | `OmniGen2` | https://github.com/VectorSpaceLab/OmniGen2 | `18e6f9d` | 없음 (스크립트는 `../cross_model_ablation/`) |
| Step1X-Edit | `Step1X-Edit` | https://github.com/stepfun-ai/Step1X-Edit | `4cca05d` | `patches/Step1X-Edit.patch`, `Step1X-Edit/step1x_test.py`, `../cross_model_ablation/from_Step1X-Edit/step1x_ablation.py` |

## 벤치마크

| 이름 | 서버 폴더 | 원본 | 커밋 | 우리 변경 |
|---|---|---|---|---|
| Proactive Defense Benchmark (CIDR 지표 논문 공개 코드) | `pdbench` | https://github.com/proactivedefensebenchmark/proactivedefensebenchmark | `36dc872` | `pdbench/chain2.sh`, `pdbench/chain_ours.sh`, `pdbench/faceshield_bench/`(FaceShield 프로토콜 재현 실행·채점 스크립트) |

이 벤치마크의 SimSwap 실행은 얼굴 정렬을 하지 않는 방식이다. 공개 수치는 모두 그 프로토콜을 전제로 한다.
