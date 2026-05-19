# DeepFake Generation & Prevention Repository

본 저장소는 딥페이크 이미지 생성(Generation) 및 이에 대한 무력화/예방(Prevention)에 관한 다양한 오픈소스 프레임워크와 도구들을 모아놓은 리포지토리입니다.

## 📂 디렉터리 구조 및 설명 (Directory Structure)

1. **`Prevention/` (딥페이크 생성 예방 및 무력화 도구 모음)**
   - 다양한 딥페이크 생성 및 제어 프레임워크가 모여 있습니다:
     - **`ComfyUI`**: 노드 기반의 스테이블 디퓨전 이미지 생성 인터페이스.
     - **`DiffFace`**: 디퓨전 모델 기반의 페이스 스왑/조작 기법.
     - **`DiffSwap`**: 디퓨전 기반 고화질 페이스 스왑 기술.
     - **`facefusion`**: 고성능 올인원 페이스 스왑 및 보정 도구.
     - **`InstantID`**: 단 한 장의 사진으로 아이덴티티를 보존하며 이미지를 생성하는 기술.
     - **`IP-Adapter`**: 이미지 프롬프트를 처리하는 어댑터 모델 관련 코드.
     - **`SimSwap`**: 임의의 얼굴에 대해 스왑 가능한 프레임워크.
     - **`neutral_distribution/`**: 중립 분포 관련 분석 코드.

2. **`GAN/` (GAN 기반 이미지 생성 모델)**
   - **`StarGAN`**: 다중 도메인 간 이미지 변환(Image-to-Image Translation) 모델.
   - **`hyperstyle`**: GAN 인버전(Inversion) 기법을 이용한 이미지 편집/재구성 모델.

3. **`InstantID/`**
   - InstantID의 개별 테스트 및 파이프라인 구성 스크립트(`infer.py`, `infer_full.py` 등)가 모여 있는 독립 폴더입니다.

---

## 🛠 Git 관리 및 정리 정책 (Git Management Policy)

저장소 크기를 슬림하게 유지하고, 대용량 바이너리 데이터 업로드 오류를 방지하기 위해 다음과 같이 정리되었습니다:

1. **대용량 파일 배제 (`.gitignore`)**:
   - 가상환경 폴더 (`GAN/StarGAN/venv_StarGAN/` 등) 제외.
   - 모델 가중치 파일 (`*.pth`, `*.ckpt`, `*.pt`, `*.onnx`, `*.dat`, `*.bin`, `*.hash`) 및 캐시/로그 아웃풋 제외.
   - 이미지 데이터셋 및 아카이브 파일 (`*.zip`, `*.tar`, `*.gz` 등) 제외.
2. **서브 디렉터리 `.git` 백업**:
   - 클론해서 가져온 오픈소스 프로젝트들 내부의 `.git` 히스토리를 `.git_backup`으로 안전하게 이름 변경하여, 루트 Git 저장소에서 서브 폴더의 모든 소스 코드와 커스텀 수정 내역을 일반 파일로 완벽히 추적할 수 있도록 구성했습니다.
