#!/bin/bash
# c 격자 하향 연장 — c=4 에서도 s_id 가 +0.022 로 공격이 살아 있어 바닥을 못 봤다.
# 본 격자가 끝난 뒤 이어서 돈다.
set -u
E=/data2/deepfake/exp256
until [ -f $E/logs/CGRID_DONE ]; do sleep 20; done
CS="1 2 3" SEEDS="1 2 3" bash $E/run_cgrid.sh
touch $E/logs/CGRIDLOW_DONE
echo "CGRIDLOW_DONE $(date)"
