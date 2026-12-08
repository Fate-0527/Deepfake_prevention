#!/bin/bash
# DiffSwap 벤치마크 (4 active defenses: dfrap, faceshield, ours_t010, ours_t025)
# GPU 0에서 구동

BASE=/data2/deepfake/DeepFake_Prevention/Prevention
DIFFSWAP_DIR=$BASE/no_prompt_image_edit/DiffSwap
TARGET_IMG=/data2/deepfake/target_candidates/m1.5.png
PROT_DIR=/data2/deepfake/protected_m15
BENCH_DIR=/data2/deepfake/bench_m15
NOTIFY=$BASE/swap_runners/notify.py

export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH

DEFENSES="dfrap faceshield ours_t010 ours_t025"

for D in $DEFENSES; do
  echo "[DiffSwap Bench] Starting defense $D ..."
  cd $DIFFSWAP_DIR
  rm -rf data/portrait_jpg data/portrait
  mkdir -p data/portrait_jpg/source data/portrait_jpg/target
  
  # 보호본 및 타겟 복사
  cp $PROT_DIR/$D/*.png data/portrait_jpg/source/ 2>/dev/null
  for f in data/portrait_jpg/source/*.png; do
    cp $TARGET_IMG data/portrait_jpg/target/$(basename $f) 2>/dev/null
  done

  T0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 python pipeline.py > /tmp/diffswap_bench_$D.log 2>&1
  
  OUT_DEST=$BENCH_DIR/diffswap_$D
  mkdir -p $OUT_DEST
  
  for res in data/portrait/swap_res_ori/diffswap_0.01/*/; do
    sid=$(basename $res)
    cp "$res/m1.5.png" "$OUT_DEST/$sid.png" 2>/dev/null
  done
  
  N=$(ls $OUT_DEST/*.png 2>/dev/null | wc -l)
  DT=$(( $(date +%s) - T0 ))
  echo "[DiffSwap Bench] Completed $D: $N / 200 images in $((DT/60)) mins"
  
  python3 $NOTIFY "[DeepFake] DiffSwap x $D 완료 ($N/200)" "DiffSwap $D 방어본 벤치마크 완료: $N/200
$(python3 $BASE/swap_runners/status.py 2>/dev/null)"
done

echo "[DiffSwap Bench] ALL DEFENSES COMPLETED!"
python3 $NOTIFY "[DeepFake] ✅ DiffSwap 벤치마크 4종 전체 완료" "DiffSwap x 4방어 완료
$(python3 $BASE/swap_runners/status.py 2>/dev/null)"
