#!/bin/bash
# 1차: tau_vae 스윕. tau_id 는 파일럿 P75 도달선(-0.12)에 고정해
#      tau_vae 만 구속 조건이 되도록 분리한다.
E=/data2/deepfake/exp256
bash $E/run_tau.sh V1 0.58 -0.12   # tau_vae = 파일럿 P50 + 0.05
bash $E/run_tau.sh V2 0.66 -0.12   # P75 + 0.05
bash $E/run_tau.sh V3 0.71 -0.12   # P90 + 0.05
echo "PHASE1_DONE $(date)"
