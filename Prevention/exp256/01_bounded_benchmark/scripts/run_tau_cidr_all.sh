#!/bin/bash
E=/data2/deepfake/exp256
export CONDS="clean T0 I1 I2 V2 V3 G1 G3 G4"
MODEL=klein9b bash $E/run_tau_cidr.sh
MODEL=qwen2511 bash $E/run_tau_cidr.sh
echo "TAU_CIDR_ALL_DONE $(date)"
