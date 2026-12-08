#!/bin/bash
# InstantID 벤치마크 (4 active defenses: dfrap, faceshield, ours_t010, ours_t025)
# GPU 1에서 구동

BASE=/data2/deepfake/DeepFake_Prevention/Prevention
INSTANTID_DIR=$BASE/Instant/InstantID-faceswap
TARGET_IMG=/data2/deepfake/target_candidates/m1.5.png
PROT_DIR=/data2/deepfake/protected_m15
BENCH_DIR=/data2/deepfake/bench_m15
NOTIFY=$BASE/swap_runners/notify.py
PYTHON_ENV=/data2/cache/pipeline/envs/instantid_faceswap/bin/python

DEFENSES="dfrap faceshield ours_t010 ours_t025"

for D in $DEFENSES; do
  echo "[InstantID Bench] Starting defense $D ..."
  OUT_DEST=$BENCH_DIR/instantid_$D
  mkdir -p $OUT_DEST
  
  T0=$(date +%s)
  cd $INSTANTID_DIR
  PYTHONPATH=$INSTANTID_DIR SRC_DIR=$PROT_DIR/$D OUT=$OUT_DEST TARGET=$TARGET_IMG CUDA_VISIBLE_DEVICES=1 \
    $PYTHON_ENV $BASE/swap_runners/swap_instantid.py > /tmp/instantid_bench_$D.log 2>&1
  
  N=$(ls $OUT_DEST/*.png 2>/dev/null | wc -l)
  DT=$(( $(date +%s) - T0 ))
  echo "[InstantID Bench] Completed $D: $N / 200 images in $((DT/60)) mins"
  
  python3 $NOTIFY "[DeepFake] InstantID x $D 완료 ($N/200)" "InstantID $D 방어본 벤치마크 완료: $N/200
$(python3 $BASE/swap_runners/status.py 2>/dev/null)"
done

echo "[InstantID Bench] ALL DEFENSES COMPLETED!"
python3 $NOTIFY "[DeepFake] ✅ InstantID 벤치마크 4종 전체 완료" "InstantID x 4방어 완료
$(python3 $BASE/swap_runners/status.py 2>/dev/null)"
