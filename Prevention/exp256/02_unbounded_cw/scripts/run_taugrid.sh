#!/bin/bash
# τ 비교 설계 (2026-10-12 개정)
# 폐기한 설계: τ_vae × τ_id 3x3 격자. 두 항이 대체 관계이고 각 축에 깊이 임계가
#   있다는 결과가 나온 뒤에는, 이미 평평함이 확인된 얕은 구간에 칸을 낭비한다.
# 개정 설계: 축을 분리해 깊이 곡선을 먼저 그린다. τ_vae 와 τ_id 는 스케일이 달라
#   숫자로 직접 비교할 수 없고, (화질, CIDR) 평면의 파레토 전선으로만 비교된다.
#   ① VAE 단독 깊이 곡선 (w_id=0)  — 보유: 0.10=0.437, 0.679=0.174. 사이를 채운다
#   ② ID  단독 깊이 곡선 (w_vae=0) — 보유: -0.12=0.432, -0.566=A_Ideep
#   ③ 중간 깊이 조합 — 둘 다 적당히 깊을 때 UB_tau10(0.540, Linf 101)에
#      Linf 손실 없이 도달하는지. 이게 최종 설정 후보다.
E=/data2/deepfake/exp256
W=${1:-0}
while [ "$W" -gt 0 ] && kill -0 "$W" 2>/dev/null; do sleep 120; done
echo "=== τ 깊이 곡선 시작 $(date) ==="
# ① VAE 단독 (ID 항 완전 차단: w_id=0)
bash $E/run_pipeline.sh V1_t30 0.30 -0.12 1.0 0.0 200 6 64
bash $E/run_pipeline.sh V1_t50 0.50 -0.12 1.0 0.0 200 6 64
# ② ID 단독 (VAE 항 완전 차단: w_vae=0, τ_vae 도 1.05 로 둬 이중 차단)
bash $E/run_pipeline.sh I1_t25 1.05 -0.250 0.0 1.0 200 6 64
bash $E/run_pipeline.sh I1_t40 1.05 -0.400 0.0 1.0 200 6 64
# ③ 중간 깊이 조합
bash $E/run_pipeline.sh MX_mid 0.50 -0.350 1.0 1.0 200 6 64
bash $E/run_pipeline.sh MX_dp  0.30 -0.450 1.0 1.0 200 6 64
echo "TAUGRID_DONE $(date)"
