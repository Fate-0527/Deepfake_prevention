# 비교1 크로스모델 — 핵심 발견 (2026-07-28 새벽)

## 발견: instruction 기반 편집기는 신원을 충실히 안 옮긴다
OmniGen2에 FLUX-VAE 보호본으로 headswap(89 CelebA, instruction "Replace the face…") 실측:

| 지표 | 값 | 의미 |
|---|---|---|
| **ISM_clean** | **0.141** | clean 스왑이 소스 신원 거의 못 옮김 (Qwen+BFS는 0.60) |
| 유효 N (ISM_clean≥0.30) | **5/89** | face-swap 성립 소스가 거의 없음 |
| ISM_prot | 0.077 | — |
| CIDR(유효셋) | 0.303 (n=5) | 표본 5개뿐이라 무의미 |
| 출력교란 LPIPS(clean vs prot) | 0.419 | 보호가 출력을 **크게 바꾸긴 함** |
| 출력교란 SSIM | 0.509 | 〃 |
| BRISQUE clean→prot | 29.2→28.8 | 화질붕괴는 없음 |

## 해석
- **OmniGen2(instruction 스왑)는 소스와 "닮은 새 얼굴"을 생성할 뿐 신원 충실도가 낮음** (ISM 0.14, 파일럿 주석도 ~0.34 예상). Qwen이 강한 건 **BFS LoRA(신원충실 face-swap 학습)** 덕분.
- 따라서 **CIDR/ISM 기반 "신원 보호" 비교는 OmniGen2엔 부적합** (보호할 신원이 애초에 약함).
- 보호 자체는 출력을 교란함(LPIPS 0.42)이나, 이는 "신원 보호"가 아니라 "출력 변화"임.

## 시사점 — 비교1 재설계 필요
FLUX-계열 편집기(Step1X, FLUX-Kontext)도 **plain instruction이면 같은 약한-신원 문제 예상.** 크로스모델 "face-swap 방어 일반화"를 제대로 하려면:
- **(a)** FLUX/OmniGen2용 **face-swap LoRA**(BFS 등가물)를 찾아 신원충실 스왑을 만든 뒤 비교, 또는
- **(b)** **Qwen2509+BFS**에 집중 (Qwen VAE 공유 → 우리 τ0.10 보호본 직접 적용, 신원충실 보장), 또는
- **(c)** 크로스모델을 "출력 교란(LPIPS/BRISQUE)" 지표로 재정의 (약한 주장).

→ 사용자 결정 필요.

## 산출물
- OmniGen2 스왑: `celeba_study/swaps_omnigen2_{clean,prot}` (89+89), 시각확인 `results/omnigen2_check.png`
