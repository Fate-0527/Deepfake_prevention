#!/bin/bash
E=/data2/deepfake/exp256
export CONDS="FS8 FS12 INIT ANTI DFRAP"
MODEL=klein9b bash $E/run_tau_cidr.sh
MODEL=qwen2511 bash $E/run_tau_cidr.sh
echo "BASE_CIDR_DONE $(date)"
