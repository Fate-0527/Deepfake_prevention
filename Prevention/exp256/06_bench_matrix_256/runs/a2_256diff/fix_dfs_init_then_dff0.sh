#!/bin/bash
# 1) GPU0 DiffFace 작업자(PID 2061686, cmua 미포함 목록) 종료 대기
# 2) DiffSwap init 재실행: img00000070 은 Initiative 보호본에서 소스 검출 실패 → 199쌍 데이터셋이라 셔플 순열·배치 이웃이
#    다른 조건과 어긋났다. 그 쌍 소스만 clean 원본으로 대체해 200쌍(같은 순열)으로 돌리고, 그 쌍 출력은 버린다(n=199).
#    대체는 그 쌍 자신의 출력에만 영향(이웃이 끌어오는 z_src 는 타깃 잠재).
# 3) GPU0 에 DiffFace 작업자(cmua 포함) 투입
set -u
E=/data2/deepfake/exp256; A2=$E/runs/a2_256diff; D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
BAD=img00000070; G=0
while kill -0 2061686 2>/dev/null; do sleep 60; done
echo "[fix] GPU0 작업자 종료 확인 $(date '+%m-%d %H:%M') — DiffSwap init 재실행"
W=$A2/work_dfs/init_fix; rm -rf $W; mkdir -p $W/tests $W/data/portrait_jpg/source $W/data/portrait_jpg/target
for f in checkpoints configs data_preprocessing fill_mtcnn_scrfd.py ldm pipeline.py src utils; do ln -s $D/$f $W/$f; done
ln -s $D/tests/face_swap.sh $W/tests/face_swap.sh; cp $A2/dfs_seed/faceswap_portrait.py $W/tests/faceswap_portrait.py
tail -n +2 $A2/pairs.csv | tr -d '\r' | while IFS=, read -r pid s t; do
  if [ $pid = $BAD ]; then cp $E/src256/celeba/$pid.png $W/data/portrait_jpg/source/$pid.png
  else cp $E/prot/celeba/init/$pid.png $W/data/portrait_jpg/source/$pid.png; fi
  cp "$t" $W/data/portrait_jpg/target/$pid.png; done
ts=$(date +%s)
( cd $W && export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH && \
  DIFFSWAP_PAIRED=1 DIFFSWAP_GPU=$G DIFFSWAP_SEED=0 DIFFSWAP_MTCNN_FILL_PY=$HOME/miniforge3/envs/blendface/bin/python \
  python pipeline.py > $A2/logs/diffswap_init_fix.log 2>&1 )
np=$(grep -o "\[paired\] 1:1 페어 [0-9]*쌍" $A2/logs/diffswap_init_fix.log | tail -1)
NEW=$A2/work_dfs/init_fix_out; rm -rf $NEW; mkdir -p $NEW
for dd in $W/data/portrait/swap_res_ori/diffswap_0.01/*/; do pid=$(basename $dd)
  [ $pid = $BAD ] && continue; [ -f "$dd/$pid.png" ] && cp "$dd/$pid.png" $NEW/$pid.png; done
n=$(ls $NEW/*.png | wc -l)
if [ "$np" = "[paired] 1:1 페어 200쌍" ] && [ $n -eq 199 ]; then
  mkdir -p $A2/archive; mv $A2/swaps/diffswap/init $A2/archive/diffswap_init_199perm
  mv $NEW $A2/swaps/diffswap/init
  echo "[fix] diffswap/init 교체 완료: $np, 출력 $n (img00000070 = Initiative 소스 검출 실패로 결측) $(( $(date +%s)-ts ))초"
else
  echo "[fix] ⚠ 교체 안 함: $np, 출력 $n — 확인 필요"
fi
echo "[fix] GPU0 DiffFace 작업자(cmua 포함) 투입 $(date '+%m-%d %H:%M')"
cd $A2 && setsid nohup bash dff_worker2.sh 0 >> logs_driver.log 2>&1 < /dev/null &
