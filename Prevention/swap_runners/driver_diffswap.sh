#!/bin/bash
D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
S=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq
T=/data2/deepfake/target_candidates/m1.5.png
C=/data2/deepfake/clean_swaps_m15
NOTIFY=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/notify.py
export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
cp $S/*.png data/portrait_jpg/source/; cp $T data/portrait_jpg/target/
T0=$(date +%s)
CUDA_VISIBLE_DEVICES=0 python pipeline.py > /tmp/diffswap_m15.log 2>&1
RC=$?
mkdir -p $C/diffswap
for d in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do
  sid=$(basename $d); cp "$d/m1.5.png" $C/diffswap/$sid.png 2>/dev/null
done
N=$(ls $C/diffswap/*.png 2>/dev/null|wc -l); DT=$(( $(date +%s) - T0 ))
if [ "$N" -ge 190 ]; then
  python3 $NOTIFY "[DeepFake] ✅ DiffSwap clean 200 완료" "DiffSwap clean 재생성 완료
생성: $N/200 (dlib 검출 실패분 제외)
소요: $((DT/60))분
출력: $C/diffswap"
else
  python3 $NOTIFY "[DeepFake] ❌ DiffSwap 실패" "DiffSwap 실패 (rc=$RC, $N/200)

--- 로그 ---
$(grep -vE 'it/s|%\|' /tmp/diffswap_m15.log | tail -30)"
fi
