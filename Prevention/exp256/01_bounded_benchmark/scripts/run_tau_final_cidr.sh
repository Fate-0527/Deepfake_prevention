#!/bin/bash
E=/data2/deepfake/exp256
export CONDS="I1_800 E12"
MODEL=klein9b bash $E/run_tau_cidr.sh
MODEL=qwen2511 bash $E/run_tau_cidr.sh
echo "TAU_FINAL_CIDR_DONE $(date)"
