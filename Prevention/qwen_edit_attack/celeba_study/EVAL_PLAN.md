# 평가 지표 계획 (EVAL_PLAN) — v1 (2026-09-05)

정본(FaceShield 100-페어 · CelebA-HQ + VGGFace2-HQ · 전부 1024) 위에서 두 그룹의 지표를 **분리** 산출.
지표군 1(FaceShield 대응) / 지표군 2(NullSwap·ID-Eraser 대응). 상태: ☐ 미착수 · ◐ 진행 · ☑ 완료.

---
## 데이터 전제 (정본 ②)
- 소스/타겟: `faceshield_bench/bench_lists.json` 100 페어 × {celebahq, vggface2hq}. 페어 타겟(source_i→target_i).
- 표준화 소스+마스크: `fsbench/src/{ds}`, `fsbench/mask/{ds}` (prep_mainexp_masks, 1024). [☑ celebahq 100/100, vgg 100/100]
- 보호소스(방어별, 1024): [☑] **완료 — 10방어 × 2ds × 100 = 2000장, 전부 1024** (`fsbench/prot/{ds}/{method}`).
  - `g4`(CW 공격 직접) · `init`(PG U-Net 신규) · 나머지 8종은 **δ 리프팅**: δ = prot_native − Resize_native(원본) → 1024 bilinear 업샘플 → 표준 clean-1024에 적용 후 clamp. 소스는 `pdbench/faceshield_bench/out/{ds}/{m}/protected`(정본과 동일 100페어, 인덱스 정합 검증 완료).
  - 계획의 7종 + 보너스 3종(`disrupting`,`pgd`,`leat`).
  - **감사: L∞(/255) — baseline 6, FaceShield 12~32, Anti 9~17, Ours-G4 120~137.** 예산 비정합 → 2.2 표 병기 필수.
- 스왑(페어타겟, 10모델 × 방어 × 2ds): `fsbench/swap/{ds}/{method}/{model}/{pid}.png`  [☐]
- 스왑 모델(10): simswap, inswapper, diffface, diffswap, faceadapter, ipadapter, klein4b, klein9b, qwen2509, qwen2511  ※라인업 확정 필요(현행 bench는 uniface/blendswap/instantid). → **확정: 결정 라인업 10종**

## FR·도구 확보 [의존성]
- ArcFace = antelopev2 glintr100 (보유 ☑)  ※공격 앙상블 glint360k와 겹쳐 누수 → 헤드라인은 disjoint FR 권장
- FaceNet = facenet_pytorch InceptionResnetV1(pretrained=vggface2) — `frscore` env에 설치 ☑ (기존 env엔 없었음)
- VGGFace = **deepface VGG-Face (VGG16, 4096-d)** — `frscore` env에 확보 ☑
  - ⚠️ 기존 `compute_ideraser_table4_exact.py`의 'VGGFace'는 **ImageNet ResNet50 fallback**(얼굴 모델 아님). `vggface_all_defenses.csv`(n=112)는 신뢰 불가 → 정본에서 재산출.
- SFace = OpenCV FaceRecognizerSF + `fr_models/face_recognition_sface_2021dec.onnx` (보유 ☑, 로드확인)
- FID = pytorch-fid — `frscore` env에 설치 ☑ (기존 env엔 없었음)
- LPIPS(alex), SSIM(skimage) — `frscore` env ☑
- **채점 전용 격리 env `frscore`** (deepface+tf-cpu, torch2.5.1, facenet, lpips, pytorch-fid, skimage, insightface). 기존 env 무변경.

---
## 지표군 1 — FaceShield 대응 (표4 형식: 스왑모델 × [L2↑, ISM↓, PSNR↓], 데이터셋별)  [☐]
정의:
- **ISM↓** = mean cos( ArcFace(보호-swap_i), ArcFace(원본소스_i) )
- **L2↑**  = mean ‖ clean-swap_i − 보호-swap_i ‖₂  (출력 픽셀, [0,1] 또는 논문식 스케일 확인)
- **PSNR↓**= mean PSNR( clean-swap_i, 보호-swap_i )  (출력)
대상: 방어별(우리 방어셋) × 10 스왑모델 × 2 데이터셋. 표 = 모델(행) × 방어(열), 셀 = L2/ISM/PSNR.
산출물: `fsbench/results/table_faceshield_{ds}.csv` + md.

## 지표군 2 — NullSwap / ID-Eraser 대응
### 2.1 신원매칭 Acc (표2 형식: FR모델 × [Acc5↓, Acc1↓], 방어별)  [☐]
정의: 프로브 = **보호된 소스 이미지**, 갤러리 = **clean 소스 100(또는 전체) 임베딩**. FR별로 프로브를 갤러리에 매칭 → 정답 신원이 Top-5/Top-1에 드는 비율. 낮을수록 방어.
FR 4종: ArcFace, FaceNet, VGGFace, SFace. 표 = FR(행) × 방어(열), 셀 = Acc5/Acc1 + Average행.
산출물: `fsbench/results/table_idmatch_{ds}.csv`.
※주의: 이건 **스왑이 아니라 보호소스 자체의 FR 회피** 측정.

### 2.2 보호소스 화질 (표3 형식: 방어 × [FID↓, PSNR↑, SSIM↑, LPIPS↓])  [☐]
정의: **원본 소스 vs 보호 소스**. FID=집합 대 집합(100장), PSNR/SSIM/LPIPS=쌍별 평균.
산출물: `fsbench/results/table_quality_{ds}.csv`.

### 2.3 스왑 신원유사도 (표4/ID-Eraser 형식: 스왑모델 × [ArcF↓, VGGF↓], 방어별)  [☐]
정의: mean cos( FR(보호-swap_i), FR(clean-swap_i) ) — **보호합성 vs clean합성** 신원 유사도. FR=ArcFace, VGGFace. 낮을수록 방어.
대상: 10 스왑모델 × 방어 × 2 데이터셋. 표 = 모델(행) × 방어(열), 셀 = ArcF/VGGF + Average.
산출물: `fsbench/results/table_swapsim_{ds}.csv`.

---
## 실행 순서
0. [☑] 정본 마스크 200/200  ·  ① 예비표 1024 교정 완료(`PILOT_table_corrected.md`)
1. [☐] 라인업·ISM정의(2.1 소스레벨, 2.3 prot-vs-clean) 사용자 확정
2. [☑] FR 확보 완료 (frscore env)
3. [☑] 보호소스 생성 완료 (10방어 × 2ds × 100, 전부 1024)
4. [☐] 페어타겟 스왑(10모델 × 방어 × 2ds × 100)
5. [☐] 채점: 그룹1(ISM/L2/PSNR) · 2.1(Acc 4FR) · 2.2(FID/PSNR/SSIM/LPIPS) · 2.3(ArcF/VGGF)
6. [☐] 표/그림 산출 (+ 누수 없는 FR 헤드라인)

## 미해결/확인 필요
- [x] 스왑 라인업 = **결정 10종**(simswap·inswapper·diffface·diffswap·faceadapter·ipadapter·klein4b·klein9b·qwen2509·qwen2511) — 사용자 확정 2026-09-05
- [~] 2.1 프로브 정의: **보호소스**를 clean 갤러리(100)에 100-way 검색, top-1/5 (NullSwap 표2 해석) — 사용자 재확인 대기
- [x] 3·4 승인: FID 설치·SFace 확보 완료, VGGFace 확보중
- [ ] L2/PSNR 스케일·정규화 관례(FaceShield 표4 수치대역 맞추기)
- [x] VGGFace 구현체 = deepface VGG-Face(VGG16) 확정
- [ ] 예비(현행 단일타겟 112) 결과는 pilot로 병기할지
- [ ] **ε 정합 Ours 행 추가 여부** — G4 L∞ 120 vs baseline 6. 리뷰어 최대 공격 지점.
- [ ] stage 4 스왑 규모: 7방어×10모델×2ds×100 = 14,000장 (VAE 4모델만 ~90 GPU시간). 착수 전 ETA 실측 필요.
- [ ] DiffFace/DiffSwap/Face-Adapter 페어 러너 부재 — DiffSwap은 소스×타겟 전조합 구조라 우회 필요.
