#!/bin/bash
E=/data2/deepfake/exp256
export CONDS="UB_t95 UB_i05"
MODEL=klein9b bash $E/run_tau_cidr.sh
MODEL=qwen2511 bash $E/run_tau_cidr.sh
echo "UB2_CIDR_DONE $(date)"
