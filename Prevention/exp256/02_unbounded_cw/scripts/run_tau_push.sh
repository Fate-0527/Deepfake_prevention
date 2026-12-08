#!/bin/bash
# τ_vae 를 0.95 위로 더 밀어 LPIPS 바닥과 CIDR 붕괴점을 찾는다
E=/data2/deepfake/exp256
bash $E/run_pipeline.sh UB_t98 0.98 -0.12
bash $E/run_pipeline.sh UB_t99 0.995 -0.12
echo "TAU_PUSH_DONE $(date)"
