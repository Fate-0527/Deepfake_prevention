#!/bin/bash
# UB_tau10(s_vae 0.099 / s_id -0.566 / CIDR 0.540)의 출처 분리.
# 기존 절제(UB_noID/noVAE/R00/R100)는 전부 s_vae 0.68~0.99 의 얕은 띠에서만 측정돼
# 깊은 영역에서 어느 항이 CIDR 을 내는지 말해주지 못한다. 깊은 단독 두 칸을 추가한다.
#   A_Vdeep : VAE 단독, 깊게  (w_id=0,  τ_vae=0.10)  — UB_noID 와 같은 축의 깊은 점
#   A_Ideep : ID  단독, 깊게  (w_vae=0, τ_id=-0.566) — UB_tau10 의 s_id 를 홀로 재현
# 둘을 UB_tau10 과 비교하면 0.540 이 VAE 때문인지 ID 때문인지 가려진다.
E=/data2/deepfake/exp256
W=${1:-0}
while [ "$W" -gt 0 ] && kill -0 "$W" 2>/dev/null; do sleep 120; done
echo "=== 선행(pid $W) 종료, 깊은 단독 절제 시작 $(date) ==="
bash $E/run_pipeline.sh A_Vdeep 0.10  -0.12  1.0 0.0
bash $E/run_pipeline.sh A_Ideep 1.05  -0.566 0.0 1.0
echo "ATTRIB_DONE $(date)"
