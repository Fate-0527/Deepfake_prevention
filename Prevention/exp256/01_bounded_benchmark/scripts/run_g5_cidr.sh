#!/bin/bash
E=/data2/deepfake/exp256
export CONDS="G5"
MODEL=klein9b bash $E/run_tau_cidr.sh
MODEL=qwen2511 bash $E/run_tau_cidr.sh
echo "G5_CIDR_DONE $(date)"
