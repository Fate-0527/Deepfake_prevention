# 실험 구성 (최종본, 2026-07-26)

> 문헌 분석(DATASET_SIZE_JUSTIFICATION / RELATED_WORK_METHODS) 종합 후 확정.

## 0. 위협 모델 & Novelty
범용 편집기 **Qwen-Image-Edit-2511 + BFS-LoRA**로 face-swap (`image=[body,head]`, 마스크 없음).
이 모델은 ArcFace를 안 쓰고 **VAE로 신원을 읽음** → 기존 ArcFace 교란 방어 무효(실측: cw_vae_arcface 실패)
→ **ArcFace-free 범용 편집기의 face-swap을 VAE로 방어하는 최초 연구.**

Novelty 3조건 교집합 (선행연구 없음): face-swap(2장) × 범용편집기(ArcFace無) × 순수 VAE 목적함수.
가장 가까운 선행: My Face Is Mine(face-swap+VAE지만 대상이 ArcFace 스왑기), Flux-Guard(범용+VAE지만 단일편집).

## 1. 데이터셋 (공격 산출물 확보 완료)
| 데이터셋 | Qwen VAE | FLUX VAE |
|---|---|---|
| FFHQ | 89 (본실험) + 30 (크로스) | 29 (크로스) |
| CelebA-HQ (face-swap 표준) | 200 (주 실험) | 89 (크로스) |

- 규모: 이미지별 VAE공격 계열 42~200 → CelebA-HQ 200(FaceShield 대응). meanL2 Qwen 27.8 / FLUX 110.4.
- 유효표본: 각 모델 clean-swap ISM≥0.30 소스만 CIDR 집계. "N=xx (ISM_clean≥0.30)" 명시.

## 2. 실험 3단 + 크로스모델
- **Exp 1 — InstructPix2Pix 편집 (SD1.5 계열)**: 우리 vs EditShield/PhotoGuard/PGD + 원본.
  instruction-img2img(마스크 없음)라 우리 구조와 정합. "방법 우수성"을 표준 벤치에서 증명.
- **Exp 2 — Qwen 편집 (BFS off)**: 우리 + 원본. IP2P→Qwen 계보 연결. 같은 20B 모델 편집 task.
- **Exp 3 — Qwen + BFS face-swap ★핵심**: 우리 vs ArcFace공격(실패)/PhotoGuard-VAE/PGD + 원본.
  새 위협에서 기존 방어 다 무너지고 우리만 통함 = novelty.
- **크로스모델**: OmniGen2 / Qwen2509 / (BAGEL). 2 VAE그룹 × coupled/decoupled + 전이(TE).

계보: InstructPix2Pix(2023,SD1.5) → Qwen-Image-Edit(2025,20B), 둘 다 instruction img2img 편집기.
Exp2→3는 같은 Qwen에서 BFS 토글만 다름 → "범용편집기+BFS=face-swap"을 실험으로 직접 증명.

## 3. 비교 방법 (baseline)
Ours(얼굴영역 VAE True CW-L2) / PhotoGuard(whole VAE targeted) / PGD-Linf(얼굴영역) /
ArcFace공격(glintr100, 실패 증명) / 무방어(하한).
※ 기존 face-swap 방어(NullSwap 등)는 ArcFace 전용이라 Qwen에 직접 수치비교 불가 → "ArcFace공격 실패"로 대체.

## 4. 지표 (Baek et al. ICML'26)
은닉성: MSE/PSNR/SSIM/LPIPS (x vs x_adv) · 신원: **CIDR**(주)+ISM(보조) · 시각품질: BRISQUE(benign-nullification)
· 교란: MSE/LPIPS (G(x) vs G(x_adv)) · 크로스모델: +TE. 코드: metrics_full.py (SET 파라미터화 필요).

## 5. 스토리라인 (실험→주장)
1. Exp1: 공격 알고리즘이 기존 VAE공격보다 우수 (표준 벤치)
2. Exp2: 최신 20B 모델 편집에서도 통함
3. Exp3: BFS 켜면 face-swap → 기존 방어 무효, 우리만 통함 ★
4. 크로스모델: OmniGen2/BAGEL 등 타 최신 편집기 일반화 + BRISQUE로 화질붕괴 없음 증명

## 6. 현재 상태
- ✅ 완료: 전 CW 공격(FFHQ+CelebA-HQ, Qwen+FLUX), FFHQ 6+BRISQUE 지표, 하이퍼파라미터 스윕 3종, 문헌 4문서
- ⏳ 남음: 스왑(Exp3 CelebA-HQ face-swap → Exp2 Qwen편집 → Exp1 IP2P → 크로스모델) + 지표 계산
- 미해결: BAGEL flash-attn(sm_120) 빌드, PhotoGuard/PGD baseline 재실행 코드

## 7. 실행 우선순위
1. Exp3 CelebA-HQ face-swap 스왑 (공격 완료됨, GPU 유휴 → 바로 가능) → 유효N → 지표
2. baseline 재실행 코드 (PhotoGuard/PGD/ArcFace를 Qwen VAE에)
3. Exp1 IP2P (cross_model_ablation에 IP2P 코드 有)
4. 크로스모델 + BAGEL
