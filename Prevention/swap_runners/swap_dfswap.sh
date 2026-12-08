#!/bin/bash
# swap_dfswap.sh <소스디렉터리> <태그> <GPU> — DiffSwap 전용 (공유 data 디렉터리, 순차 실행 필수)
set -u
SRC=$1; TAG=$2; G=$3
O=/data2/deepfake/idonly20_swaps; T=/data2/deepfake/target_candidates/m1.5.png
D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
cp $SRC/*.png data/portrait_jpg/source/; cp $T data/portrait_jpg/target/
CUDA_VISIBLE_DEVICES=$G python pipeline.py >>/tmp/sw_${TAG}_dfs.log 2>&1
mkdir -p $O/${TAG}_diffswap
for d in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do sid=$(basename $d); cp "$d/m1.5.png" $O/${TAG}_diffswap/$sid.png 2>/dev/null; done
echo "${TAG}_diffswap=$(ls $O/${TAG}_diffswap/*.png 2>/dev/null|wc -l)"
