#!/bin/bash
E=/data2/deepfake/exp256
while pgrep -f run_tau_push >/dev/null; do sleep 180; done
bash $E/run_ablate_terms.sh
