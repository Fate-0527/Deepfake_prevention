#!/bin/bash
set -u
# Face-Adapter 전체프레임 복원본으로 재생성 (기존 512 크롭 출력 폐기)
FA=/data2/deepfake/DeepFake_Prevention/Prevention/Face-Adapter
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
export CUDA_VISIBLE_DEVICES=1

single () { # $1=태그 $2=소스루트 $3=출력
  local S=/tmp/fasrc_$1; rm -rf $S /tmp/fao_$1; mkdir -p $S
  while read i; do cp $2/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
  ( cd $FA && FA_FULLFRAME=1 timeout 3600 ~/miniforge3/envs/ip-adapter/bin/python infer.py \
      -s $S -t /tmp/fa_tgt -o /tmp/fao_$1 > /tmp/fa_redo_$1.log 2>&1 )
  mv $3 ${3}_oldcrop 2>/dev/null; mkdir -p $3
  cp /tmp/fao_$1/swap/*.png $3/ 2>/dev/null
  echo "  $1 = $(ls $3/*.png 2>/dev/null|wc -l)/17"
}
echo "[단일 타겟]"
single clean /data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq /data2/deepfake/clean_swaps_m15/faceadapter
single G2  /data2/deepfake/enc2/G2  /data2/deepfake/tauswap/faceadapter_G2
single G3a /data2/deepfake/abl/G3a  /data2/deepfake/tauswap/faceadapter_G3a
single G3b /data2/deepfake/abl/G3b  /data2/deepfake/tauswap/faceadapter_G3b
single G4  /data2/deepfake/enc4/G4  /data2/deepfake/tauswap/faceadapter_G4
echo "[본 실험 clean]"
for D in celebahq vggface2hq; do
  O=/data2/deepfake/main_exp/clean/$D/faceadapter
  mv $O ${O}_oldcrop 2>/dev/null; mkdir -p $O
  rm -rf /tmp/fa_ff_$D
  ( cd $FA && FA_FULLFRAME=1 FA_PAIRS=/data2/deepfake/main_exp/meta/pairs_$D.csv \
      timeout 7200 ~/miniforge3/envs/ip-adapter/bin/python infer.py \
      -s /tmp/fa_src -t /tmp/fa_tgt -o /tmp/fa_ff_$D > /tmp/fa_ff_$D.log 2>&1 )
  cp /tmp/fa_ff_$D/swap/*.png $O/ 2>/dev/null
  echo "  $D = $(ls $O/*.png 2>/dev/null|wc -l)/100"
done
cd $R && python3 notify.py "[DeepFake] Face-Adapter 전체프레임 재생성 완료" "512 크롭 출력 -> 원본 타겟 프레임 역워프 복원. 다른 모델과 화각 일치."
echo FA_REDO_DONE
