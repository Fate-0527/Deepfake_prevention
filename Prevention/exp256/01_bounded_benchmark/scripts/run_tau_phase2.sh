#!/bin/bash
# 2차: tau_id 스윕. tau_vae 는 달성률이 포화하는 0.66(V2) 에 고정.
E=/data2/deepfake/exp256
bash $E/run_tau.sh I1 0.66 -0.30   # 거의 도달 불가 (엄격)
bash $E/run_tau.sh I2 0.66 -0.21   # 파일럿 P50 + 0.05
bash $E/run_tau.sh I4 0.66 -0.04   # P90 + 0.05
echo "PHASE2_DONE $(date)"
