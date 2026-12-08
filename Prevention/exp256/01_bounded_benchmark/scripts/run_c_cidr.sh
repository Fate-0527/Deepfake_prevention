#!/bin/bash
E=/data2/deepfake/exp256
export CONDS="C50 C20"
MODEL=klein9b bash $E/run_tau_cidr.sh
MODEL=qwen2511 bash $E/run_tau_cidr.sh
echo "C_CIDR_DONE $(date)"
