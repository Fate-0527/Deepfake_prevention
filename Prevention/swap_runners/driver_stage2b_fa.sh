#!/bin/bash
set -u
# Stage 2b-2 — Face-Adapter clean 합성 (페어 모드), 2데이터셋 x 100쌍
FA=/data2/deepfake/DeepFake_Prevention/Prevention/Face-Adapter
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
for D in celebahq vggface2hq; do
  O=/data2/deepfake/main_exp/clean/$D/faceadapter; mkdir -p $O
  ( cd $FA && CUDA_VISIBLE_DEVICES=1 FA_PAIRS=/data2/deepfake/main_exp/meta/pairs_$D.csv \
      timeout 7200 ~/miniforge3/envs/ip-adapter/bin/python infer.py \
      -s /tmp/fa_src -t /tmp/fa_tgt -o /tmp/fa_clean_$D > /tmp/fa_clean_$D.log 2>&1 )
  cp /tmp/fa_clean_$D/swap/*.png $O/ 2>/dev/null
  echo "$D faceadapter = $(ls $O/*.png 2>/dev/null|wc -l)/100"
done
cd $R && python3 notify.py "[DeepFake] Stage2b 전량 완료" "$(for d in celebahq vggface2hq; do echo "$d: ins=$(ls /data2/deepfake/main_exp/clean/$d/inswapper/*.png 2>/dev/null|wc -l) ipa=$(ls /data2/deepfake/main_exp/clean/$d/ipadapter/*.png 2>/dev/null|wc -l) fa=$(ls /data2/deepfake/main_exp/clean/$d/faceadapter/*.png 2>/dev/null|wc -l)"; done)"
echo STAGE2B_FA_DONE
