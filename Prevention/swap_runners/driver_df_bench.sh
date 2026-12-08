#!/bin/bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
for DEFN in dfrap faceshield ours_t010 ours_t025; do
  ./df_half.sh $DEFN 0 0 &
  ./df_half.sh $DEFN 1 1 &
  wait
  N=$(ls /data2/deepfake/bench_m15/diffface_$DEFN/*.png 2>/dev/null|wc -l)
  python3 notify.py "[DeepFake] DiffFace x $DEFN 완료 ($N/200)" "DiffFace 벤치마크 $DEFN: $N/200

$(python3 status.py 2>/dev/null)"
done
python3 notify.py "[DeepFake] DiffFace 벤치마크 전체 완료" "DiffFace x 4방어 완료

$(python3 status.py 2>/dev/null)"
