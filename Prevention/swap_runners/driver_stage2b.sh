#!/bin/bash
set -u
# Stage 2b — 신규 3종(inswapper / IP-Adapter / Face-Adapter) clean 합성, 2데이터셋 x 100쌍
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
export CUDA_VISIBLE_DEVICES=1
for D in celebahq vggface2hq; do
  CSV=/data2/deepfake/main_exp/meta/pairs_$D.csv
  O=/data2/deepfake/main_exp/clean/$D
  PAIRS_CSV=$CSV OUT=$O/inswapper ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py >>/tmp/s2b.log 2>&1
  echo "$D inswapper = $(ls $O/inswapper/*.png 2>/dev/null|wc -l)/100"
  PAIRS_CSV=$CSV OUT=$O/ipadapter ~/miniforge3/envs/ip-adapter/bin/python swap_ipadapter_pair.py >>/tmp/s2b.log 2>&1
  echo "$D ipadapter = $(ls $O/ipadapter/*.png 2>/dev/null|wc -l)/100"
done
python3 notify.py "[DeepFake] Stage2b inswapper/IP-Adapter 완료" "$(for d in celebahq vggface2hq; do echo "$d: ins=$(ls /data2/deepfake/main_exp/clean/$d/inswapper/*.png 2>/dev/null|wc -l) ipa=$(ls /data2/deepfake/main_exp/clean/$d/ipadapter/*.png 2>/dev/null|wc -l)"; done)
Face-Adapter 페어 러너 작성 후 이어서 진행합니다."
echo STAGE2B_PART1_DONE
