# inj_probe — 주입 단 항이 독립 축인가 (순전파 전용 게이트)

사용자 지시(11-12): IDGuardian 의 신원 주입 단 공격을 우리 방법에 붙이기 전,
그 항이 **우리 VAE 항과 중복인지** 먼저 본다. 착수 여부를 가르는 검사다.

## 왜 이 검사가 먼저인가

IDGuardian(IP-Adapter SDXL)에서 신원 조건 `y` 는 **저차원 CLIP 임베딩**이다.
우리(Qwen 헤드스왑)에서 `y` 는 **head 이미지의 VAE 잠재 4096 토큰 그 자체**이고,
우리는 이미 그것을 VAE 항으로 직접 때린다.
→ 주입 항 신호가 `s_vae` 의 단조 함수에 불과할 위험이 크다.
그렇다면 [[attn-mass-floor]] 의 어텐션 항과 같은 실패(독립 축 아님)가 반복된다.

## 측정

IDGuardian `pgd_protect` 의 A/B 를 그대로 옮긴다 — **z_t 를 고정하고 신원 조건만 바꾼다**:

```
v_adv   = transformer(cat[z_t, z_body, z_head_adv  ], t)[:, :n_gen]
v_clean = transformer(cat[z_t, z_body, z_head_clean], t)[:, :n_gen]
s_inj = cos(v_adv, v_clean)          # 낮을수록 궤적이 많이 틀어짐
rel   = ||v_adv - v_clean|| / ||v_clean||
```
- 역전파 없음(`torch.no_grad`). 원 논문도 UNet 역전파를 하지 않는다 (확인: `scripts/IDGuardian_train.py`).
- 원 논문의 `score_star[:, :3]` 잠재→픽셀 사상은 **쓰지 않는다** (잠재 채널과 RGB 는 무관).
  여기서는 방향이 아니라 **크기**만 재므로 그 사상이 필요 없다.
- z_t 는 클린 조건으로 20스텝 flow-matching 궤적을 한 번 돌려 실제 경로에서 뽑는다(CFG 끔).
  시점 인덱스 {0, 5, 10, 15}, 노이즈 시드 3개 평균.
- v_clean 은 전 칸 공통이므로 (t, seed) 당 1회만 계산해 재사용한다.

## 설계 — 2요인

| 사다리 | 출처 | 움직이는 것 | 고정되는 것 |
|---|---|---|---|
| τ_vae | tau_deep_256 (T065→C_V20) | s_vae 0.649 → 0.200 | s_id ≈ 0.57~0.64 |
| τ_id | tau_id_070 (I070→Im020) | s_id 0.70 → −0.20 | **s_vae ≈ 0.70 고정** |

τ_id 사다리에서는 s_vae 가 붙박이다. 따라서 **거기서 s_inj 가 체계적으로 움직이면
그것은 s_vae 로 설명되지 않는 몫**이다. 이게 이 설계의 핵심이다.

## 판정 규칙 (결과 보기 전에 확정)

- **통과(붙일 값어치 있음)**: τ_id 사다리에서 s_inj 의 변화폭이, 같은 사다리 clean→끝 구간의
  측정 잡음(시드·시점 분산)의 3배를 넘고 단조에 가깝다.
- **기각(중복)**: τ_id 사다리에서 s_inj 가 평탄하고, τ_vae 사다리에서만 움직인다.
  → 주입 항은 VAE 항의 되풀이이며, 네 번째 실패가 예약돼 있다.
- 보조: clean 칸은 s_inj = 1.000 이어야 한다(위생 검사).

## 경로

- 로컬 `/data2/deepfake/exp256/runs/inj_probe/`  (결과 `RESULT.md`, 원자료 `out/inj_probe.json`)
- 원격 `/home/deepfake/exp256_assist/inj_probe/` (Blackwell, Qwen 20B 적재 ~41GB)
- 논문 코드 사본 (읽기 전용, 실행 안 함):
  `<scratchpad>/idguardian_src/repo/scripts/IDGuardian_train.py`
