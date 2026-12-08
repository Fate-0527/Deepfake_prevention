#!/bin/bash
set -u
E=/tmp/exp
DFRAP=/data2/deepfake/DeepFake_Prevention/Prevention/DF_RAP
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
SC=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/benchmark_results/scripts
QPY=/home/deepfake/miniforge3/envs/qwen-edit/bin/python
IPY=/home/deepfake/miniforge3/envs/instantid/bin/python
SPY=/home/deepfake/miniforge3/envs/simswap/bin/python
ISMPY=/data2/cache/pipeline/envs/instantid_faceswap/bin/python
PXPY=/data2/cache/pipeline/envs/protect_image/bin/python
LOG=$SC/../orch.log; SETS=(clean1024 clean512 prot_dfrap prot_faceshield prot_ours)
rm -f $E/QWEN_DONE $E/IID_DONE $E/METRICS_DONE
echo "[$(date)] local_swaps start" >> $LOG

# Job A: Qwen GPU0 all sets (skip-existing)
(
  for s in "${SETS[@]}"; do
    SRC_DIR=$E/$s OUT=$E/swap_qwen/$s CUDA_VISIBLE_DEVICES=0 $QPY /tmp/qwen_batch.py >> $SC/../qwen.log 2>&1
    echo "[$(date)] qwen $s: $(ls $E/swap_qwen/$s/*.png 2>/dev/null|wc -l)/30" >> $LOG
  done
  touch $E/QWEN_DONE
) &

# Job B: InstantID GPU1 all sets + SimSwap ours
(
  cd $IID
  for s in "${SETS[@]}"; do
    SRC_DIR=$E/$s OUT=$E/swap_instantid/$s CUDA_VISIBLE_DEVICES=1 $IPY instantid_batch.py >> $SC/../iid.log 2>&1
    echo "[$(date)] iid $s: $(ls $E/swap_instantid/$s/*.png 2>/dev/null|wc -l)/30" >> $LOG
  done
  cd $DFRAP
  SRC_DIR=$E/prot_ours OUT=$E/swap_simswap/prot_ours CUDA_VISIBLE_DEVICES=1 $SPY /tmp/simswap_batch.py >> $SC/../ss.log 2>&1
  echo "[$(date)] simswap ours: $(ls $E/swap_simswap/prot_ours/*.png 2>/dev/null|wc -l)/30" >> $LOG
  touch $E/IID_DONE
) &

# Job C: metrics after both
(
  while [ ! -f $E/QWEN_DONE ] || [ ! -f $E/IID_DONE ]; do sleep 120; done
  echo "[$(date)] swaps done -> metrics" >> $LOG
  $ISMPY /tmp/ism_metrics.py >> $SC/../metrics.log 2>&1
  $PXPY /tmp/pixel_lpips_metrics.py >> $SC/../metrics.log 2>&1
  $PXPY $SC/build_table.py >> $SC/../metrics.log 2>&1
  touch $E/METRICS_DONE
  echo "[$(date)] METRICS_DONE" >> $LOG
) &
wait
