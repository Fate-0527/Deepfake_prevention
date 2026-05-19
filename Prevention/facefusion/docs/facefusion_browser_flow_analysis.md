# FaceFusion Browser UI 작동 방식 분석

이 문서는 FaceFusion이 브라우저 UI로 실행될 때 어떤 코드 경로를 따라 동작하는지 단계별로 정리한 분석 문서이다. 이후 브라우저 UI가 아닌 터미널 기반 조작 방식으로 확장할 때 참고하기 위한 구조 설명을 포함한다.

## 1. 전체 구조 요약

FaceFusion은 겉으로는 브라우저 기반 앱처럼 보이지만, 실제 핵심 처리 구조는 CLI, job, workflow, processor 엔진으로 이루어져 있다. Gradio 브라우저 UI는 이 처리 엔진 위에 얹힌 입력/조작 레이어에 가깝다.

전체 흐름은 다음과 같다.

```text
facefusion.py
  -> facefusion.core.cli()
    -> facefusion.program.create_program()
    -> facefusion.args.apply_args()
    -> facefusion.core.route()
      -> run
        -> facefusion.uis.core.init()
        -> facefusion.uis.core.launch()
        -> Gradio UI
        -> instant_runner
        -> job_manager / job_runner
        -> core.process_step()
        -> workflows
        -> processors
        -> onnxruntime inference
```

핵심은 브라우저 UI에서 버튼을 눌러도 최종 처리 함수는 기존 CLI/job 처리 함수인 `process_step()`으로 내려간다는 점이다.

## 2. 최초 진입점

프로그램 시작점은 `facefusion.py`이다.

```python
if __name__ == '__main__':
	conda.setup()
	core.cli()
```

`facefusion.py`는 다음 일을 한다.

1. `OMP_NUM_THREADS`를 `1`로 설정한다.
2. Conda 환경 관련 설정을 수행한다.
3. `facefusion.core.cli()`를 호출한다.

즉 실제 실행 제어는 거의 전부 `facefusion/core.py`로 넘어간다.

## 3. CLI 초기화 흐름

`facefusion.core.cli()`는 FaceFusion의 모든 실행 모드가 공통으로 거치는 입구이다.

주요 흐름은 다음과 같다.

```text
core.cli()
  -> pre_check()
  -> signal handler 등록
  -> create_program()
  -> validate_args()
  -> parse_args()
  -> apply_args()
  -> route()
```

각 단계의 의미는 다음과 같다.

1. `pre_check()`
   - Python 버전 확인
   - `curl` 설치 여부 확인
   - `ffmpeg` 설치 여부 확인

2. `create_program()`
   - argparse 기반 CLI 명령어와 옵션을 구성한다.
   - `run`, `headless-run`, `batch-run`, `job-run` 등의 subcommand가 여기서 등록된다.

3. `validate_args()`
   - 사용자가 넘긴 CLI 인자가 유효한지 확인한다.

4. `apply_args()`
   - 파싱한 인자를 `state_manager`에 저장한다.
   - 브라우저 UI든 headless 실행이든 이후 코드는 대부분 `state_manager.get_item()`으로 상태를 읽는다.

5. `route()`
   - `command` 값에 따라 실제 실행 경로를 분기한다.

## 4. 실행 모드 분기

`facefusion.core.route()`는 사용자가 어떤 명령어를 실행했는지에 따라 경로를 나눈다.

주요 command는 다음과 같다.

```text
run           브라우저 UI 실행
headless-run  브라우저 없이 단일 작업 실행
batch-run     패턴 기반 배치 실행
job-*         job 생성, 수정, 제출, 실행
benchmark     성능 측정
force-download 모델 강제 다운로드
```

브라우저 UI를 띄우는 경로는 `command == 'run'`이다.

```text
route()
  -> command == 'run'
    -> common_pre_check()
    -> processors_pre_check()
    -> ui layout pre_check()
    -> ui.init()
    -> ui.launch()
```

여기서 중요한 점은 `run`만 Gradio UI를 실행한다는 것이다. `headless-run`, `batch-run`, `job-run`은 이미 브라우저 없이 처리 엔진을 사용할 수 있는 구조다.

## 5. 상태 관리 구조

FaceFusion은 대부분의 설정과 입력값을 `state_manager`에 저장한다.

`facefusion/state_manager.py`는 내부적으로 두 개의 상태 dict를 갖는다.

```python
STATE_SET =
{
	'cli': {},
	'ui': {}
}
```

이 구조의 목적은 CLI 컨텍스트와 UI 컨텍스트를 분리하면서도 필요할 때 동기화하기 위한 것이다.

주요 함수는 다음과 같다.

```text
init_item(key, value)  cli/ui 양쪽에 초기값 저장
get_item(key)          현재 컨텍스트의 값 읽기
set_item(key, value)   현재 컨텍스트에 값 쓰기
sync_item(key)         ui 값을 cli 쪽으로 복사
clear_item(key)        현재 컨텍스트의 값 제거
```

브라우저 UI에서 source 파일을 올리거나 target 파일을 선택하면 각 컴포넌트의 event handler가 `state_manager.set_item()`을 호출한다.

## 6. Gradio UI 초기화

브라우저 UI의 핵심 파일은 `facefusion/uis/core.py`이다.

`ui.init()`은 Gradio 실행 전 환경을 설정한다.

```text
ui.init()
  -> GRADIO_ANALYTICS_ENABLED = 0
  -> GRADIO_TEMP_DIR 설정
  -> Gradio warning 억제
  -> Gradio 내부 처리 일부 override
```

`ui.launch()`는 실제 Gradio Blocks를 만든다.

```text
ui.launch()
  -> gradio.Blocks(...)
  -> 선택된 ui_layout import
  -> layout.render()
  -> layout.listen()
  -> layout.run(ui)
```

layout은 `facefusion/uis/layouts` 아래에 있다. 기본값은 `default` layout이다.

## 7. 기본 UI 레이아웃

기본 브라우저 화면은 `facefusion/uis/layouts/default.py`에서 구성된다.

`render()`는 화면에 보이는 컴포넌트들을 배치한다.

주요 컴포넌트는 다음과 같다.

```text
about
processors
source
target
output
terminal
ui_workflow
instant_runner
job_runner
job_manager
preview
face_selector
face_masker
face_detector
face_landmarker
processor별 options
```

`listen()`은 각 컴포넌트의 이벤트를 연결한다.

예를 들어 다음과 같은 이벤트가 등록된다.

```text
source 파일 변경
target 파일 변경
processor 선택 변경
model dropdown 변경
slider 값 변경
preview frame 변경
start button 클릭
```

## 8. UI 컴포넌트의 역할

각 UI 컴포넌트는 보통 두 가지 함수를 가진다.

```text
render()
  -> Gradio 컴포넌트 생성
  -> 필요한 경우 register_ui_component() 호출

listen()
  -> change/click/release 이벤트 연결
  -> 이벤트 발생 시 state_manager 갱신
```

예를 들어 `source.py`는 사용자가 source 파일을 선택했을 때 `source_paths`를 갱신한다.

```text
SOURCE_FILE.change(update, ...)
  -> update(files)
    -> state_manager.set_item('source_paths', file_names)
```

`target.py`도 같은 방식으로 `target_path`를 갱신한다.

```text
TARGET_FILE.change(update, ...)
  -> update(file)
    -> state_manager.set_item('target_path', file.name)
```

processor 옵션 UI도 마찬가지다. 예를 들어 `face_swapper_options.py`는 모델 dropdown 값이 바뀌면 다음 작업을 수행한다.

```text
face_swapper model dropdown 변경
  -> 기존 inference pool clear
  -> state_manager.set_item('face_swapper_model', value)
  -> pre_check()로 모델 다운로드/검증
  -> pixel boost 선택지 갱신
```

## 9. Start 버튼 이후 처리 흐름

브라우저 UI에서 Start 버튼을 누르면 `facefusion/uis/components/instant_runner.py`가 동작한다.

이 파일의 핵심 흐름은 다음과 같다.

```text
INSTANT_RUNNER_START_BUTTON.click(run, ...)
  -> instant_runner.run()
    -> collect_step_args()
    -> create_and_run_job(step_args)
      -> job_manager.create_job()
      -> job_manager.add_step()
      -> job_manager.submit_job()
      -> job_runner.run_job(job_id, process_step)
```

즉 UI에서 바로 processor를 실행하는 것이 아니라, 현재 UI 상태를 기반으로 임시 job을 만들고 job runner에 태운다.

`create_and_run_job()` 내부에서 job key들은 UI 상태에서 CLI 상태로 동기화된다.

```python
for key in job_store.get_job_keys():
	state_manager.sync_item(key)
```

그 다음 `job_runner.run_job()`이 `core.process_step()`을 호출한다.

## 10. Job 구조

FaceFusion은 작업을 job JSON으로 관리한다.

job은 대략 다음 구조를 가진다.

```json
{
	"version": "1",
	"date_created": "...",
	"date_updated": "...",
	"steps": [
		{
			"args": {},
			"status": "drafted"
		}
	]
}
```

job 상태는 디렉터리로 구분된다.

```text
.jobs/drafted
.jobs/queued
.jobs/failed
.jobs/completed
```

주요 흐름은 다음과 같다.

```text
create_job()
  -> drafted job 생성

add_step()
  -> job에 step args 추가

submit_job()
  -> drafted -> queued 이동

run_job()
  -> queued job 실행
  -> 성공 시 completed로 이동
  -> 실패 시 failed로 이동
```

브라우저 UI의 instant runner도 이 job 시스템을 그대로 사용한다.

## 11. process_step() 이후 실제 처리

`core.process_step()`은 job runner가 각 step을 실행할 때 호출하는 함수다.

흐름은 다음과 같다.

```text
process_step(job_id, step_index, step_args)
  -> step_args에 job_args 병합
  -> apply_args(step_args, state_manager.set_item)
  -> common_pre_check()
  -> processors_pre_check()
  -> conditional_process()
```

`conditional_process()`는 선택된 processor들에 대해 먼저 `pre_process('output')`을 호출한다.

```text
for processor_module in selected_processors:
  processor_module.pre_process('output')
```

그 다음 target 파일 타입에 따라 workflow를 선택한다.

```text
target이 이미지
  -> image_to_image.process()

target이 비디오
  -> image_to_video.process()
```

## 12. 이미지 처리 workflow

이미지 처리는 `facefusion/workflows/image_to_image.py`에서 이루어진다.

전체 단계는 다음과 같다.

```text
image_to_image.process()
  -> setup()
  -> prepare_image()
  -> process_image()
  -> finalize_image()
```

각 단계의 의미는 다음과 같다.

1. `setup()`
   - content analyser로 target 이미지 검사
   - 기존 temp 삭제
   - 새 temp 디렉터리 생성

2. `prepare_image()`
   - target 이미지를 temp image로 복사
   - output scale을 반영한 해상도 조정

3. `process_image()`
   - source 이미지 읽기
   - target temp image 읽기
   - temp mask 추출
   - 선택된 processor들을 순서대로 실행
   - 처리된 이미지를 temp image에 저장

4. `finalize_image()`
   - temp 결과물을 output path로 저장
   - temp 디렉터리 정리

processor 호출 구조는 다음과 같다.

```text
for processor_module in selected_processors:
  temp_vision_frame, temp_vision_mask = processor_module.process_frame(inputs)
  processor_module.post_process()
```

## 13. 비디오 처리 workflow

비디오 처리는 `facefusion/workflows/image_to_video.py`에서 이루어진다.

전체 단계는 다음과 같다.

```text
image_to_video.process()
  -> setup()
  -> extract_frames()
  -> process_video()
  -> merge_frames()
  -> restore_audio()
  -> finalize_video()
```

각 단계의 의미는 다음과 같다.

1. `setup()`
   - content analyser로 video 검사
   - temp 디렉터리 정리 및 생성

2. `extract_frames()`
   - ffmpeg로 비디오 프레임을 temp 디렉터리에 추출
   - trim frame, fps, resolution 반영

3. `process_video()`
   - temp frame 목록을 가져온다.
   - `ThreadPoolExecutor`로 프레임을 병렬 처리한다.
   - 각 프레임은 `process_temp_frame()`에서 processor chain을 통과한다.

4. `merge_frames()`
   - 처리된 temp frame들을 ffmpeg로 다시 비디오로 병합한다.

5. `restore_audio()`
   - source audio가 있으면 교체한다.
   - 없으면 원본 target audio를 복원한다.

6. `finalize_video()`
   - temp 정리
   - output video 존재 여부 확인

비디오의 각 프레임 처리 흐름은 다음과 같다.

```text
process_temp_frame()
  -> reference frame 읽기
  -> source image/audio/voice frame 읽기
  -> target frame 읽기
  -> mask 추출
  -> selected processors 순차 실행
  -> mask merge
  -> temp frame 저장
```

## 14. Processor 플러그인 구조

processor는 `facefusion/processors/modules` 아래에 모듈별로 존재한다.

예시:

```text
age_modifier
background_remover
deep_swapper
expression_restorer
face_debugger
face_editor
face_enhancer
face_swapper
frame_colorizer
frame_enhancer
lip_syncer
```

processor loader는 `facefusion/processors/core.py`에 있다.

processor 모듈은 다음 메서드를 반드시 가져야 한다.

```text
get_inference_pool
clear_inference_pool
register_args
apply_args
pre_check
pre_process
post_process
process_frame
```

이 구조 덕분에 새 processor를 추가하거나 기존 processor를 CLI/UI 양쪽에서 공통으로 사용할 수 있다.

## 15. Face Swapper 예시

`face_swapper`는 대표적인 processor이다.

주요 함수는 다음과 같다.

```text
register_args()
  -> CLI 옵션 등록

apply_args()
  -> CLI args를 state_manager에 반영

pre_check()
  -> 모델 hash/source 확인 및 다운로드

pre_process()
  -> source image, target, output path 유효성 검사

process_frame()
  -> 실제 face swap 처리

post_process()
  -> cache 및 inference pool 정리
```

`process_frame()` 흐름은 다음과 같다.

```text
source face 추출
target faces 선택
각 target face에 대해:
  -> target face scale 보정
  -> swap_face()
```

`swap_face()` 내부에서는 다음 작업이 일어난다.

```text
target face landmark 기준으로 crop/warp
mask 생성
pixel boost 처리
ONNX 모델 inference
결과 normalize
원본 frame에 paste_back
```

ONNX 모델 호출은 `forward_swap_face()`에서 수행된다.

```text
face_swapper = get_inference_pool().get('face_swapper')
face_swapper.run(None, face_swapper_inputs)
```

## 16. ONNX Inference 관리

모델 추론 세션은 `facefusion/inference_manager.py`가 관리한다.

핵심 흐름은 다음과 같다.

```text
get_inference_pool()
  -> execution_device_ids 확인
  -> execution_providers 확인
  -> inference_context 생성
  -> 없으면 create_inference_pool()
  -> InferenceSession 생성
```

`create_inference_session()`은 `onnxruntime.InferenceSession`을 생성한다.

```python
InferenceSession(model_path, providers = inference_providers)
```

provider는 `execution.py`에서 구성된다.

지원 가능한 provider 예시는 다음과 같다.

```text
cpu
cuda
tensorrt
directml
rocm
migraphx
coreml
openvino
qnn
```

## 17. Preview 처리

브라우저 UI의 preview는 최종 output 처리와 별도 경로를 가진다.

`facefusion/uis/components/preview.py`는 target/source/옵션 변경 이벤트를 감지해 preview image를 갱신한다.

흐름은 다음과 같다.

```text
update_preview_image()
  -> source frames 읽기
  -> target frame 읽기
  -> process_preview_frame()
```

`process_preview_frame()`에서도 processor의 `pre_process('preview')`와 `process_frame()`이 호출된다.

즉 preview도 processor 로직을 공유하지만, ffmpeg 기반 최종 output workflow를 타지는 않는다.

## 18. 현재 구조에서 터미널화가 쉬운 이유

FaceFusion은 이미 브라우저 UI와 처리 엔진이 어느 정도 분리되어 있다.

브라우저 UI의 역할은 다음에 가깝다.

```text
파일 선택
옵션 선택
state_manager 값 변경
job 생성
job 실행
preview 표시
output 표시
```

실제 처리는 이미 다음 공통 엔진이 담당한다.

```text
state_manager
job_manager
job_runner
process_step
workflows
processors
inference_manager
```

따라서 터미널 기반 조작 방식은 기존 processor/workflow를 새로 만들 필요 없이, Gradio component layer를 터미널 component layer로 바꾸는 방향이 적합하다.

## 19. 터미널 기반 확장 방향

권장되는 확장 방향은 다음과 같다.

```text
새 command 추가
  -> terminal 또는 tui

새 terminal layer 추가
  -> processor 선택
  -> processor별 model 선택
  -> source/target/output path 입력
  -> 옵션값 편집
  -> job step 생성
  -> process_step 실행
```

가장 안전한 설계는 기존 job 시스템을 그대로 사용하는 방식이다.

```text
terminal UI
  -> state_manager 또는 step_args 구성
  -> job_manager.create_job()
  -> job_manager.add_step()
  -> job_manager.submit_job()
  -> job_runner.run_job(job_id, process_step)
```

이렇게 하면 브라우저 UI와 headless CLI, terminal UI가 모두 같은 처리 엔진을 사용하게 된다.

## 20. 터미널화 전에 확인할 결정 사항

터미널에서 "모델을 편집한다"는 의미를 먼저 확정해야 한다.

가능한 범위는 다음과 같다.

1. processor별 모델 선택값을 편집한다.
   - 예: `face_swapper_model`, `face_enhancer_model`, `frame_enhancer_model`

2. processor별 세부 옵션을 편집한다.
   - 예: weight, blend, pixel boost, mask type, detector score

3. job step을 터미널에서 생성/수정/실행한다.
   - 브라우저 없이 작업 플로우를 구성하는 방식

4. 실제 ONNX 모델 파일 자체를 등록/교체한다.
   - 모델 metadata, hash, source path, choices 파일 수정 필요

우선 추천 범위는 1번, 2번, 3번이다. 이 범위는 기존 구조와 충돌이 적고, 안정적으로 브라우저 없는 작업 환경을 만들 수 있다.

## 21. 핵심 결론

FaceFusion의 브라우저 UI는 처리 엔진 그 자체가 아니라, `state_manager`와 `job_manager`를 조작하는 Gradio 기반 프론트엔드이다.

실제 변환 작업은 다음 공통 경로로 수행된다.

```text
job_runner.run_job()
  -> core.process_step()
  -> core.conditional_process()
  -> image_to_image 또는 image_to_video
  -> selected processor modules
  -> inference_manager
  -> onnxruntime
```

따라서 터미널 기반 기능을 만들 때는 `processors`와 `workflows`를 건드리기보다, Gradio UI가 하던 상태 편집과 job 생성 역할을 터미널 레이어가 대신하도록 설계하는 것이 가장 자연스럽다.

