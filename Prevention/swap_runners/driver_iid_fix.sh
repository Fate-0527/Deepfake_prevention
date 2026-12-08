#!/bin/bash
set -u
# InstantID 보충 (공식 스펙 전용 환경). 기존 env 는 08-26 일괄 업그레이드로 깨졌으므로 쓰지 않는다.
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
PY=/data2/cache/pipeline/envs/instantid_official/bin/python
O=/data2/deepfake/tauswap
for C in E_IRSE E_G360 E_R50; do
  i=0; while [ ! -f /tmp/es_$C.csv ] && [ $i -lt 360 ]; do sleep 60; i=$((i+1)); done
  [ -f /tmp/es_$C.csv ] || { echo "$C CSV 없음"; continue; }
  rm -rf $O/instantid_$C
  ( cd $IID && PYTHONNOUSERSITE=1 PAIRS_CSV=/tmp/es_$C.csv OUT=$O/instantid_$C CUDA_VISIBLE_DEVICES=1 \
      $PY $R/swap_instantid_pair.py >>/tmp/iid_fix.log 2>&1 )
  echo "instantid_$C = $(ls $O/instantid_$C/*.png 2>/dev/null|wc -l)/17"
done
cd $R && python3 notify.py "[DeepFake] InstantID 보충 완료(전용 env)" "$(for c in E_IRSE E_G360 E_R50; do echo -n "$c=$(ls $O/instantid_$c/*.png 2>/dev/null|wc -l) "; done)"
echo IID_FIX_DONE
