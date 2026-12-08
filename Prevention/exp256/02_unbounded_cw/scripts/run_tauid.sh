#!/bin/bash
# τ_id 스윕 — 무제약(원조) C&W + c 이진탐색, τ_vae=0.95 고정, w_vae=w_id=1.0
# 단일 c 를 이진탐색하므로 가중치는 두 항 동일(1.0:1.0)로 두고 τ 만 움직인다.
E=/data2/deepfake/exp256
# 0) c 하한 프로브가 끝날 때까지 기다린다. c_init/bsearch 가 정해지기 전에 τ 행을
#    생성하면 절단된 탐색(c>=62.5)으로 만든 보호본이 되어 전부 재생성해야 한다.
#    GPU1 을 프로브와 나눠 쓰는 것도 막는다.
while [ ! -f "$E/logs/CFLOOR_DONE" ]; do sleep 120; done
echo "=== c 하한 프로브 완료 $(date) ==="
# 1) 생성만 끝난 UB_vaeOFF 의 스왑·채점 회수 (생성 단계는 20/20 이라 건너뜀)
bash $E/run_pipeline.sh UB_vaeOFF 1.05 -0.12 1.0 1.0
# 2) c 하한 프로브 결과물의 CIDR (CF62/CF16/CF4/CF1)
for c in 62 16 4 1; do
  [ "$(ls $E/tau/CF$c/*.png 2>/dev/null|wc -l)" -ge 20 ] && bash $E/run_pipeline.sh CF$c 0.95 -0.12 1.0 1.0
done
echo "CFLOOR_CIDR_DONE $(date) — τ_id 스윕은 c 설정 확정 후 run_tauid2.sh 로"
