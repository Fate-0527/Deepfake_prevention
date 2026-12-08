# 재부팅 후 복귀 노트 (2026-07-27 새벽)

A6000를 NVML 고치려 재부팅함. 재부팅 후 이 순서로 이어가면 됨.

## 상태 스냅샷
- **Blackwell(BLACKWELL_HOST:2222, user deepfake)**: Qwen **τ=0.10 재실행 체인**이 돌고 있음 (재부팅과 무관, 계속 진행).
  - 스크립트 `/tmp/chain_t010.sh`, 로그 `/tmp/chain_t010.log` (attack 200 → swap 200 prot).
  - 출력: `~/Proactive_Defense/qwen_edit_attack/outputs/{protected_celebahq_qwen_t010, swaps_celebahq_prot_t010}`
  - 확인: `ssh -p 2222 deepfake@BLACKWELL_HOST 'grep -c "SWAP T010 PHASE DONE" /tmp/chain_t010.log; ls ...outputs/swaps_celebahq_prot_t010/*.png|wc -l'`
- **A6000 비교2 ArcFace baseline**: **공격 200/200 완료·저장됨** → `celeba_study/protected_celebahq_arcface/*.png` (200). **스왑만 남음.**

## 재부팅 직후 할 일 (A6000)
1. NVML 정상 확인: `nvidia-smi` (정상 나와야 함).
2. **arcface baseline 스왑 재실행** (공격은 skip-existing으로 건너뜀):
   ```
   cd /data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack
   setsid bash celeba_study/run_arcface_baseline.sh > /tmp/arcface_chain.log 2>&1 < /dev/null &
   ```
   - 출력 스왑: `celeba_study/swaps_celebahq_arcface/` (2 GPU, OFFLOAD=1, PROT_SUFFIX=_arcface). clean 스왑은 기존 재사용.
3. 모니터 2개 재무장: Blackwell τ0.10 (paths 위 참조), A6000 arcface swap.

## 스왑 끝나면 지표 (비교2 핵심)
- arcface baseline: `swaps_celebahq_arcface` vs sources + 기존 `swaps_celebahq_clean` 로 ISM_clean/ISM_prot/CIDR 계산.
  - metrics_full.py에 SET=celebahq 방식 재사용하되 SWAP=swaps_celebahq_arcface 로. (PROT은 protected_celebahq_arcface, x_adv suffix _arcface)
  - 환경: pixel=`/data2/cache/pipeline/envs/protect_image`, ident=`/data2/cache/pipeline/envs/instantid_faceswap`.
- 기대 결과: **ArcFace 공격 → PSNR/SSIM 양호(Linf16 whole-img) but CIDR≈0 (Qwen이 ArcFace 무시→방어 실패)** vs 우리 τ0.10 (CIDR 높음).

## 3-비교 구조 (확정)
1. **1024 VAE 편집기 face-swap 방어** (Qwen+cross-model Step1X/OmniGen2/FLUX-Kontext/Qwen2509) — novelty, 기존연구 없음.
2. **ID-임베딩 공격(NullSwap/Anti-Forgery) vs VAE 공격(우리)** — 같은 Qwen에서 ID공격 실패 증명 = 지금 만든 arcface baseline.
3. **img2img 편집(SD1.5 512) 우리 CW vs PhotoGuard/DiffusionGuard** — PhotoGuard 결과 이미 있음(`~/ytj_workspace/photoguard`, `outputs/SD1.5_Img2Img/photoguard`).

## 참고 수치 (완료분)
- CelebA-HQ τ=0.25: CIDR 0.448, PSNR@1024 36.4/SSIM0.90, PSNR@256 42.75/0.98. 유효N 187/200.
- TAU 결정 0.10 (pick_tau + PSNR≥30 두 규칙 수렴). Baek Table10 SimSwap 임퍼셉티빌리티: PGD 36.0/0.90, Anti-Forgery 39.1/0.95, NullSwap 30.5/0.95.
- 결과 문서: `celeba_study/results/{CELEBAHQ_RESULTS.md, TAU_SELECTION_FORPPT.md, tau_grid_visibility.png}`
