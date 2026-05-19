# SimSwap 이미지 합성 구조 분석 (추론 중심)

이 문서는 SimSwap에서 이미지 합성이 어떤 구조로 일어나는지, 그리고 그 구조가 실제 코드에서 어떤 순서로 실행되는지를 설명한다. 설명 수준은 딥러닝과 컴퓨터비전 기본 개념을 배운 학부 4학년이 코드를 따라갈 수 있는 정도를 기준으로 한다.

핵심은 간단하다. SimSwap은 source 이미지에서 "누구 얼굴인가"를 나타내는 정체성(identity)을 뽑고, target 이미지에서 "어떤 자세/표정/조명/배경 위에 붙일 것인가"를 나타내는 속성(attribute)을 가져온다. 그 다음 생성기(generator)가 두 정보를 결합해 바뀐 얼굴 crop을 만들고, 마지막에 그 crop을 원래 target 이미지 좌표로 되돌려 붙인다.

## 1) 전체 그림

### 핵심 개념

- `source identity`: source 얼굴의 정체성 정보다. 코드에서는 ArcFace 네트워크가 뽑은 `latent_id`로 표현된다.
- `target attribute`: target 얼굴의 자세, 표정, 조명, 얼굴 방향, 대략적인 형태 정보다. 코드에서는 target 얼굴을 정렬한 crop인 `img_att` 또는 `b_align_crop_tenor`가 이 역할을 한다.
- `ArcFace`: 얼굴 이미지를 512차원 identity embedding으로 바꾸는 네트워크다. SimSwap에서는 `model.netArc(...)`로 호출된다.
- `Generator`: target crop과 source identity embedding을 합쳐 swapped face crop을 만드는 네트워크다. 코드에서는 `netG`, 구현체는 `Generator_Adain_Upsample`이다.
- `reverse2wholeimage`: 생성된 얼굴 crop을 원본 target 이미지 좌표계로 되돌리고, mask blending으로 자연스럽게 합성하는 후처리 함수다.

### 핵심 파일

- 엔트리: `test_one_image.py`, `predict.py`, `test_wholeimage_swapmulti.py`
- 옵션: `options/base_options.py`, `options/test_options.py`
- 모델 생성: `models/models.py`의 `create_model`
- 추론 본체: `models/fs_model.py`의 `fsModel`
- 생성기: `models/fs_networks.py`, `models/fs_networks_512.py`
- 얼굴 검출/정렬: `insightface_func/face_detect_crop_single.py`, `insightface_func/face_detect_crop_multi.py`
- 원본 복원: `util/reverse2original.py`의 `reverse2wholeimage`
- 선택적 마스킹: `parsing_model/model.py`의 `BiSeNet`

### 처리 흐름 요약

1. 옵션을 파싱하고 모델을 로드한다.
2. source 얼굴을 검출/정렬한 뒤 ArcFace로 identity embedding을 만든다.
3. target 얼굴을 검출/정렬해 generator 입력 crop을 만든다.
4. `fsModel.forward()`에서 `netG(img_att, latent_id)`를 호출해 swapped crop을 생성한다.
5. generator 내부에서 target feature에 source identity가 AdaIN 방식으로 주입된다.
6. 생성된 crop을 affine inverse로 원본 target 이미지에 되돌린다.
7. mask blending, 선택적 face parsing, watermark를 거쳐 파일로 저장한다.

## 2) Stage A. 옵션 파싱과 모델 로딩

### 어디서 실행되나

- `test_one_image.py`의 `if __name__ == '__main__':`
- `test_wholeimage_swapmulti.py`의 `if __name__ == '__main__':`
- `predict.py`의 `Predictor.predict(...)`

### 코드 흐름

이미지 합성은 먼저 `TestOptions`로 실행 옵션을 읽는 것에서 시작한다.

```python
opt = TestOptions().parse()
model = create_model(opt)
model.eval()
```

`create_model(opt)`는 `models/models.py`에 있고, 내부에서 `fsModel()`을 만든 뒤 `model.initialize(opt)`를 호출한다. 실제 네트워크 로딩은 `models/fs_model.py`의 `fsModel.initialize()`에서 일어난다.

### `fsModel.initialize()`에서 준비되는 것

- `self.netG`: 얼굴을 생성하는 generator다.
- `self.netArc`: source identity를 추출하는 ArcFace 네트워크다.
- 테스트 모드에서는 `self.load_network(self.netG, 'G', ...)`로 generator checkpoint를 로드한다.

`opt.crop_size`에 따라 generator 구현 파일이 갈린다.

- `crop_size == 224`: `models/fs_networks.py`
- `crop_size == 512`: `models/fs_networks_512.py`

즉, 추론이 시작되기 전에 "identity 추출기 + 얼굴 생성기"가 메모리에 준비된다.

## 3) Stage B. Source 얼굴에서 identity embedding 만들기

### 어디서 실행되나

- `test_one_image.py`
- `predict.py`
- `test_wholeimage_swapmulti.py`
- `test_wholeimage_swapsingle.py`, `test_wholeimage_swapspecific.py`, `test_wholeimage_swap_multispecific.py`

### 전체 이미지 경로에서의 source 처리

`predict.py`와 `test_wholeimage_swapmulti.py`는 source 이미지 전체를 그대로 generator에 넣지 않는다. 먼저 얼굴을 검출하고 정렬한다.

```python
img_a_whole = cv2.imread(pic_a)
img_a_align_crop, _ = app.get(img_a_whole, crop_size)
```

여기서 `app`은 `Face_detect_crop` 계열 객체다. 내부적으로 얼굴 detector가 얼굴과 landmark를 찾고, landmark 기준으로 얼굴을 정렬해 `crop_size x crop_size` crop을 만든다.

그 다음 ArcFace 입력 규격에 맞게 전처리한다.

```python
img_a = transformer_Arcface(img_a_align_crop_pil)
img_id = img_a.view(-1, img_a.shape[0], img_a.shape[1], img_a.shape[2])
img_id_downsample = F.interpolate(img_id, size=(112, 112))
latend_id = model.netArc(img_id_downsample)
latend_id = F.normalize(latend_id, p=2, dim=1)
```

### 왜 112x112로 줄이나

ArcFace는 얼굴 인식용 네트워크이고, 이 코드에서는 `112x112` 입력을 기준으로 사용한다. 따라서 source crop이 224 또는 512여도 ArcFace에 넣기 전에는 `F.interpolate(..., size=(112, 112))`로 맞춘다.

### identity embedding의 의미

ArcFace 출력 `latent_id`는 source 얼굴의 정체성을 담은 512차원 벡터다. SimSwap은 이 벡터를 generator의 AdaIN block에 넣어서 "target 얼굴처럼 보이는 crop"에 "source의 정체성"을 입힌다.

정규화는 다음 의미를 가진다.

$$
\hat{z} = \frac{z}{\|z\|_2}
$$

벡터 크기보다 방향을 중요하게 만들어, identity 비교와 주입이 더 안정적으로 일어나도록 한다.

## 4) Stage C. Target 얼굴에서 attribute crop 준비하기

### 어디서 실행되나

- `predict.py`의 `app.get(img_b_whole, crop_size)`
- `test_wholeimage_swapmulti.py`의 `app.get(img_b_whole, crop_size)`
- 비디오 경로에서는 `util/videoswap.py` 계열에서 프레임마다 동일한 방식으로 실행된다.

### 코드 흐름

target 이미지도 먼저 얼굴 검출/정렬을 거친다.

```python
img_b_whole = cv2.imread(pic_b)
img_b_align_crop_list, b_mat_list = app.get(img_b_whole, crop_size)
```

반환값은 두 가지다.

- `img_b_align_crop_list`: 정렬된 target 얼굴 crop 목록
- `b_mat_list`: 각 crop을 만들 때 사용한 affine matrix 목록

`b_mat_list`는 나중에 매우 중요하다. generator는 정렬된 crop 위에서만 합성을 수행한다. 최종 결과를 원본 이미지에 붙이려면, 이 정렬 변환을 거꾸로 돌리는 정보가 필요하다.

각 target crop은 generator 입력 tensor로 바뀐다.

```python
b_align_crop_tenor = _totensor(cv2.cvtColor(b_align_crop, cv2.COLOR_BGR2RGB))[None, ...].cuda()
```

이 tensor가 `fsModel.forward()`의 `img_att`로 들어간다. 이름은 attribute image라는 뜻에 가깝다. 즉, `img_att`는 target의 얼굴 방향, 표정, 조명, 공간 배치 정보를 담은 입력이다.

### single과 multi의 차이

- `face_detect_crop_single.py`: 검출된 얼굴 중 하나, 보통 confidence가 높은 얼굴을 대상으로 한다.
- `face_detect_crop_multi.py`: 검출된 여러 얼굴을 모두 crop list로 반환한다.

multi 경로에서는 `for b_align_crop in img_b_align_crop_list:` 루프를 돌며 target 얼굴마다 같은 source identity를 적용한다.

## 5) Stage D. `fsModel.forward()`에서 실제 합성 호출하기

### 어디서 실행되나

대표적으로 `predict.py`와 `test_wholeimage_swapmulti.py`에서 다음 형태로 호출된다.

```python
swap_result = model(None, b_align_crop_tenor, latend_id, None, True)[0]
```

`model`은 `fsModel` 인스턴스다. PyTorch `nn.Module` 호출 규칙에 따라 이 코드는 `fsModel.forward()`로 연결된다.

### `fsModel.forward()`의 핵심

`models/fs_model.py`의 핵심 줄은 다음이다.

```python
img_fake = self.netG.forward(img_att, latent_id)
if not self.isTrain:
    return img_fake
```

추론 모드에서는 loss 계산을 하지 않고 generator 출력인 `img_fake`를 바로 반환한다. 여기서 입력과 출력의 의미는 다음과 같다.

- `img_att`: target 얼굴 crop. 자세, 표정, 조명 등 attribute를 제공한다.
- `latent_id`: source 얼굴 identity embedding. "누구 얼굴로 바꿀지"를 제공한다.
- `img_fake`: source identity가 입혀진 swapped face crop이다.

따라서 SimSwap의 합성 중심부는 `netG(img_att, latent_id)`라고 볼 수 있다.

## 6) Stage E. Generator 내부 구조: target feature에 identity 주입하기

### 어디서 실행되나

- `models/fs_networks.py`의 `Generator_Adain_Upsample`
- `models/fs_networks_512.py`의 `Generator_Adain_Upsample`

224와 512 모델은 파일이 다르지만 큰 원리는 같다. target crop을 feature map으로 압축하고, 중간 residual block에서 source identity vector를 AdaIN 스타일로 주입한 뒤, 다시 이미지 크기로 복원한다.

### generator forward 흐름

`Generator_Adain_Upsample.forward(input, dlatents)`는 다음 구조로 진행된다.

```text
input target crop
  -> first_layer
  -> down1
  -> down2
  -> down3
  -> BottleNeck: 여러 개의 ResnetBlock_Adain
  -> up3
  -> up2
  -> up1
  -> last_layer
  -> output swapped crop
```

각 단계의 역할은 다음과 같다.

- `first_layer`: 7x7 convolution으로 초기 feature를 만든다.
- `down1`, `down2`, `down3`: stride 2 convolution으로 공간 크기를 줄이고 채널 수를 늘린다.
- `BottleNeck`: 가장 압축된 feature 공간에서 identity를 강하게 주입한다.
- `up3`, `up2`, `up1`: upsample과 convolution으로 다시 이미지 해상도로 복원한다.
- `last_layer`: RGB 이미지로 바꾸고 `Tanh` 후 `(x + 1) / 2`로 0~1 범위에 맞춘다.

코드에서는 skip 변수 이름이 보이지만, 현재 `fs_networks.py`의 forward에서는 U-Net처럼 skip connection을 decoder에 concatenate하지 않는다. 주요 정보 결합은 bottleneck의 AdaIN residual block에서 일어난다.

### ResnetBlock_Adain 구조

`BottleNeck`는 여러 개의 `ResnetBlock_Adain`으로 구성된다.

```python
for i in range(len(self.BottleNeck)):
    x = self.BottleNeck[i](x, dlatents)
```

각 `ResnetBlock_Adain`은 다음 순서로 작동한다.

```text
x
  -> Conv + InstanceNorm
  -> ApplyStyle(latent_id)
  -> ReLU
  -> Conv + InstanceNorm
  -> ApplyStyle(latent_id)
  -> residual add: x + y
```

여기서 `InstanceNorm`은 feature map의 채널별 통계 정보를 정규화한다. 그 다음 `ApplyStyle`이 source identity에서 나온 scale과 bias를 적용한다. 즉, target crop에서 추출된 feature의 기본 구조는 유지하되, feature 통계를 source identity 방향으로 조정하는 방식이다.

## 7) Stage F. `ApplyStyle`: latent vector를 scale/bias로 바꾸는 원리

### 어디서 실행되나

- `models/fs_networks.py`의 `ApplyStyle`
- `models/fs_networks_512.py`의 `ApplyStyle`

### 코드 흐름

`ApplyStyle`은 512차원 identity vector를 받아 feature 채널 수의 2배 길이로 변환한다.

```python
style = self.linear(latent)
style = style.view([-1, 2, x.size(1), 1, 1])
x = x * (style[:, 0] + 1.) + style[:, 1]
```

의미는 다음과 같다.

- `style[:, 0]`: 각 채널에 곱할 scale
- `style[:, 1]`: 각 채널에 더할 bias
- `x`: target crop에서 나온 중간 feature map

수식으로 쓰면 다음과 같다.

$$
x' = x \cdot (1 + s) + b
$$

여기서 `s`와 `b`는 source identity embedding에서 계산된다. 이 과정 때문에 source 얼굴의 정체성이 target feature에 주입된다.

중요한 점은 source 이미지를 generator에 직접 넣는 것이 아니라, ArcFace가 만든 identity vector만 generator에 넣는다는 것이다. 반대로 target 이미지는 identity vector가 아니라 crop image 형태로 들어가 자세와 표정 같은 attribute를 제공한다.

## 8) Stage G. 생성된 crop을 원본 이미지로 되돌리기

### 어디서 실행되나

- `util/reverse2original.py`의 `reverse2wholeimage(...)`

### 코드 흐름

generator 출력은 정렬된 얼굴 crop 좌표계에 있다. 하지만 최종 결과는 원래 target 이미지 위에 있어야 한다. 그래서 `reverse2wholeimage()`는 다음 일을 한다.

1. `b_mat_list`에 있던 affine matrix의 역행렬 `mat_rev`를 계산한다.
2. `cv2.warpAffine(swaped_img, mat_rev, orisize)`로 swapped crop을 원본 이미지 크기와 좌표계로 되돌린다.
3. 흰색 crop mask도 같은 역변환으로 원본 좌표계에 옮긴다.
4. erosion과 Gaussian blur로 mask 경계를 부드럽게 만든다.
5. 원본 target 이미지와 swapped face 이미지를 mask로 섞는다.

핵심 blending 식은 다음 의미다.

```text
final = mask * swapped_face + (1 - mask) * original_target
```

이 과정을 거치면 얼굴 중심부는 생성된 얼굴을 쓰고, 경계 부분은 원본 target과 부드럽게 이어진다.

### `use_mask`가 켜진 경우

`--use_mask` 옵션이 켜지면 `BiSeNet` face parsing 모델을 사용한다. 이 모델은 얼굴 부위와 입 주변 같은 semantic region을 추정한다. 이후 `SoftErosion`을 통해 부드러운 face mask를 만들고, 단순 사각형/타원형에 가까운 mask보다 더 정교하게 얼굴 영역을 합성한다.

## 9) Stage H. 저장과 실행 모드 차이

### 저장

이미지 경로에서는 최종적으로 `cv2.imwrite(...)`가 호출된다.

- `test_one_image.py`: generator crop 결과를 바로 저장한다.
- `test_wholeimage_swapmulti.py`: `reverse2wholeimage()` 내부에서 원본 이미지에 합성한 결과를 저장한다.
- `predict.py`: 임시 output path에 결과 이미지를 저장한 뒤 반환한다.

비디오 경로에서는 `util/videoswap.py` 계열이 프레임마다 같은 과정을 반복하고, 마지막에 비디오 파일로 묶는다.

### `test_one_image.py`와 `predict.py` 차이

`test_one_image.py`는 이미 정렬된 crop 이미지를 넣는 실험용 경로에 가깝다. 얼굴 검출, affine matrix, 원본 이미지 복원 단계가 없다. 따라서 generator가 어떻게 source identity와 target crop을 합성하는지 빠르게 확인하기 좋다.

`predict.py`는 실제 전체 이미지 합성 경로에 가깝다. source와 target 모두에서 얼굴 검출/정렬을 수행하고, target에 여러 얼굴이 있으면 mode에 따라 하나 또는 전체 얼굴을 처리하며, 마지막에 `reverse2wholeimage()`로 원본 이미지 위에 결과를 붙인다.

### single, multi, specific 모드

- single: target에서 하나의 얼굴만 골라 스왑한다.
- multi: target에서 검출된 모든 얼굴에 같은 source identity를 적용한다.
- specific: target 또는 video frame의 얼굴 identity를 특정 인물 embedding과 비교하고, `id_thres`보다 가까운 얼굴만 스왑한다.
- multispecific: 여러 source/target identity 쌍을 준비하고, 각 얼굴에 가장 가까운 identity 매칭을 찾아 스왑한다.

specific 계열은 합성 구조 자체가 달라지는 것은 아니다. 스왑할 얼굴을 고르는 조건이 앞단에 추가되고, 선택된 얼굴에 대해서는 동일하게 `netG(img_att, latent_id)`와 `reverse2wholeimage()` 흐름을 탄다.

## 10) 시퀀스 다이어그램 (추론)

아래 다이어그램은 전체 이미지 추론 경로를 기준으로 한다. `test_one_image.py`는 얼굴 검출과 원본 복원 단계를 생략한 단순 경로라고 보면 된다.

```mermaid
sequenceDiagram
    participant U as User Input
    participant E as Entry Script
    participant O as TestOptions
    participant M as fsModel
    participant D as FaceDetectCrop
    participant A as netArc
    participant G as netG
    participant R as reverse2wholeimage

    U->>E: source, target, options
    E->>O: parse()
    E->>M: create_model(opt)
    E->>D: get(source)
    D-->>E: source_crop, source_mat
    E->>A: ArcFace(source_crop_112)
    A-->>E: latent_id
    E->>D: get(target)
    D-->>E: target_crop_list, mat_list
    loop each target face
        E->>G: netG(target_crop, latent_id)
        G-->>E: swapped_crop
    end
    E->>R: reverse2wholeimage(swapped_crop_list, mat_list, target_img)
    R-->>E: final image
    E-->>U: output file
```

Generator 내부 구조는 `generator_adain_diagram.md`의 Mermaid 다이어그램과 연결해서 보면 좋다. 전체 시퀀스에서 `netG(target_crop, latent_id)`라고 표시된 한 줄이 실제로는 downsample, AdaIN ResNet blocks, upsample을 포함하는 큰 생성 네트워크다.

## 11) 합성 차단 관점에서 보면 어디가 개입 지점인가

합성 구조를 이해하면, 반대로 어디를 막으면 결과가 target 원본 그대로 유지되는지도 보인다. 여기서는 구조 이해를 위한 보조 관점으로만 짧게 정리한다.

- 엔트리 단계: `predict.py`, `test_wholeimage_swap*.py`, `test_video_swap*.py`에서 `model(...)` 호출 자체를 건너뛰면 생성이 일어나지 않는다.
- 모델 단계: `models/fs_model.py`의 추론 분기에서 `img_fake` 대신 `img_att`를 반환하면 generator 결과가 사용되지 않는다.
- 후처리 단계: `util/reverse2original.py`에서 swapped image 대신 원본 target image를 유지하면 최종 결과를 강제로 통제할 수 있다.

가장 단순하고 추적하기 쉬운 위치는 엔트리 단계다. 다만 여러 실행 경로가 있는 프로젝트에서는 모델 단계나 후처리 단계에 2차 방어를 두는 방식도 고려할 수 있다.

## 12) 요약

- SimSwap의 본질은 `source identity`와 `target attribute`를 분리한 뒤 generator에서 결합하는 것이다.
- source identity는 `model.netArc(source_crop_112)`로 얻은 `latent_id`다.
- target attribute는 얼굴 검출/정렬로 만든 target crop tensor인 `img_att`다.
- 실제 합성 중심 코드는 `fsModel.forward()`의 `self.netG.forward(img_att, latent_id)`다.
- generator는 bottleneck의 `ResnetBlock_Adain`과 `ApplyStyle`을 통해 identity vector를 feature map의 scale/bias로 주입한다.
- 최종 이미지는 `reverse2wholeimage()`가 affine inverse와 mask blending을 통해 원본 target 이미지 위에 생성 crop을 되돌려 붙인 결과다.
