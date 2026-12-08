#!/bin/bash
E=/data2/deepfake/exp256
export CONDS="UB_same UB_t80 UB_t88 UB_tau10"
MODEL=klein9b bash $E/run_tau_cidr.sh
MODEL=qwen2511 bash $E/run_tau_cidr.sh
echo "UB_CIDR_DONE $(date)"
