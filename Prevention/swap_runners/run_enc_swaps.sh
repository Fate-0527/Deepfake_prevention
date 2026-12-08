#!/bin/bash
# 인코더검정 스왑 재실행 (DiffSwap 제외 - 이미 완료)
set -u
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
P=/data2/deepfake/main_exp/meta/pairs_celebahq.csv
cd $R
for C in B3 B2; do
  OV=/data2/deepfake/enc100/$C; O=/data2/deepfake/enc100/swaps/$C; mkdir -p $O
  PAIRS_CSV=$P SRC_OVERRIDE_DIR=$OV OUT=$O/simswap CUDA_VISIBLE_DEVICES=1 /data2/cache/pipeline/envs/instantid_faceswap/bin/python swap_simswap_pair.py >>/tmp/encsw.log 2>&1
  echo "$C simswap=$(ls $O/simswap/*.png 2>/dev/null|wc -l)"
  PAIRS_CSV=$P SRC_OVERRIDE_DIR=$OV OUT=$O/uniface ~/miniforge3/envs/facefusion/bin/python swap_uniface_pair.py >>/tmp/encsw.log 2>&1
  echo "$C uniface=$(ls $O/uniface/*.png 2>/dev/null|wc -l)"
  PAIRS_CSV=$P SRC_OVERRIDE_DIR=$OV STAGE=/tmp/encbs2_$C /data2/cache/pipeline/envs/instantid_faceswap/bin/python prep_blendswap_pairs.py >>/tmp/encsw.log 2>&1
  STAGE=/tmp/encbs2_$C OUT=$O/blendswap CUDA_VISIBLE_DEVICES=1 /data2/cache/pipeline/envs/instantid_faceswap/bin/python swap_blendswap_pair.py >>/tmp/encsw.log 2>&1
  echo "$C blendswap=$(ls $O/blendswap/*.png 2>/dev/null|wc -l)"
  cd /data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
  PAIRS_CSV=$P SRC_OVERRIDE_DIR=$OV OUT=$O/instantid CUDA_VISIBLE_DEVICES=1 /data2/cache/pipeline/envs/instantid_faceswap/bin/python $R/swap_instantid_pair.py >>/tmp/encsw.log 2>&1
  cd $R
  echo "$C instantid=$(ls $O/instantid/*.png 2>/dev/null|wc -l)"
done
python3 notify.py "[DeepFake] 인코더검정 스왑 완료" "$(for c in B3 B2; do echo -n "$c: "; for m in simswap uniface blendswap diffswap instantid; do echo -n "$m=$(ls /data2/deepfake/enc100/swaps/$c/$m/*.png 2>/dev/null|wc -l) "; done; echo; done)"
echo ENC_SWAPS_DONE
