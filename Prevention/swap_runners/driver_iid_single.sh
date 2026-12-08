#!/bin/bash
set -u
# InstantID 보충: driver_enc_single.sh 가 swap_instantid_pair.py 를 InstantID 디렉터리 밖에서
# 실행해 FaceAnalysis(root='./') 가 실패했다. 여기서는 반드시 cd 후 실행한다.
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
O=/data2/deepfake/tauswap
for C in E_IRSE E_G360 E_R50; do
  # 해당 조건의 페어 CSV 가 만들어질 때까지 대기 (최대 12시간)
  i=0
  while [ ! -f /tmp/es_$C.csv ] && [ $i -lt 720 ]; do sleep 60; i=$((i+1)); done
  [ -f /tmp/es_$C.csv ] || { echo "$C CSV 없음, 건너뜀"; continue; }
  ( cd $IID && PAIRS_CSV=/tmp/es_$C.csv OUT=$O/instantid_$C CUDA_VISIBLE_DEVICES=1 \
      ~/miniforge3/envs/instantid/bin/python $R/swap_instantid_pair.py >>/tmp/iid_single.log 2>&1 )
  echo "instantid_$C = $(ls $O/instantid_$C/*.png 2>/dev/null|wc -l)/17"
done
cd $R && python3 notify.py "[DeepFake] InstantID 보충 완료" "$(for c in E_IRSE E_G360 E_R50; do echo -n "$c=$(ls $O/instantid_$c/*.png 2>/dev/null|wc -l) "; done)"
echo IID_SINGLE_DONE
