#!/bin/bash
# Overnight orchestrator: N=30 full swap pipeline + metrics. Local 2-GPU.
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
READY=(clean1024 clean512 prot_dfrap prot_faceshield)
LOG=$SC/../orch.log
echo "[$(date)] orchestrate start" >> $LOG

# ---- Job 1: pull ours from Blackwell when attack done ----
(
  while true; do
    n=$(timeout 20 ssh -p 2222 deepfake@BLACKWELL_HOST 'ls ~/Proactive_Defense/qwen_edit_attack/celeba_study/out_ens/*.json 2>/dev/null|wc -l' 2>/dev/null)
    echo "[$(date)] ours attack $n/30" >> $LOG
    [ "${n:-0}" -ge 30 ] && break
    sleep 180
  done
  mkdir -p $E/prot_ours
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:'~/Proactive_Defense/qwen_edit_attack/celeba_study/out_ens/*.png' $E/prot_ours/
  echo "[$(date)] ours pulled: $(ls $E/prot_ours/*.png|wc -l)" >> $LOG
  touch $E/OURS_READY
  # trigger ablation on Blackwell (independent)
  timeout 30 ssh -p 2222 deepfake@BLACKWELL_HOST 'cd ~/Proactive_Defense/qwen_edit_attack/celeba_study && nohup bash run_ablation.sh > /tmp/ablation.log 2>&1 &' 2>/dev/null
  echo "[$(date)] ablation triggered on BW" >> $LOG
) &

# ---- Job 2: Qwen all sets on GPU0 ----
(
  for s in "${READY[@]}"; do
    SRC_DIR=$E/$s OUT=$E/swap_qwen/$s CUDA_VISIBLE_DEVICES=0 $QPY /tmp/qwen_batch.py >> $SC/../qwen.log 2>&1
    echo "[$(date)] qwen $s done: $(ls $E/swap_qwen/$s/*.png 2>/dev/null|wc -l)" >> $LOG
  done
  while [ ! -f $E/OURS_READY ]; do sleep 60; done
  SRC_DIR=$E/prot_ours OUT=$E/swap_qwen/prot_ours CUDA_VISIBLE_DEVICES=0 $QPY /tmp/qwen_batch.py >> $SC/../qwen.log 2>&1
  echo "[$(date)] qwen ours done: $(ls $E/swap_qwen/prot_ours/*.png 2>/dev/null|wc -l)" >> $LOG
  touch $E/QWEN_DONE
) &

# ---- Job 3: InstantID all sets on GPU1, + SimSwap ours ----
(
  cd $IID
  for s in "${READY[@]}"; do
    SRC_DIR=$E/$s OUT=$E/swap_instantid/$s CUDA_VISIBLE_DEVICES=1 $IPY instantid_batch.py >> $SC/../iid.log 2>&1
    echo "[$(date)] iid $s done: $(ls $E/swap_instantid/$s/*.png 2>/dev/null|wc -l)" >> $LOG
  done
  while [ ! -f $E/OURS_READY ]; do sleep 60; done
  SRC_DIR=$E/prot_ours OUT=$E/swap_instantid/prot_ours CUDA_VISIBLE_DEVICES=1 $IPY instantid_batch.py >> $SC/../iid.log 2>&1
  echo "[$(date)] iid ours done: $(ls $E/swap_instantid/prot_ours/*.png 2>/dev/null|wc -l)" >> $LOG
  cd $DFRAP
  SRC_DIR=$E/prot_ours OUT=$E/swap_simswap/prot_ours CUDA_VISIBLE_DEVICES=1 $SPY /tmp/simswap_batch.py >> $SC/../ss.log 2>&1
  echo "[$(date)] simswap ours done: $(ls $E/swap_simswap/prot_ours/*.png 2>/dev/null|wc -l)" >> $LOG
  touch $E/IID_DONE
) &

# ---- Job 4: metrics after all swaps ----
(
  while [ ! -f $E/QWEN_DONE ] || [ ! -f $E/IID_DONE ]; do sleep 120; done
  echo "[$(date)] all swaps done -> metrics" >> $LOG
  $ISMPY /tmp/ism_metrics.py >> $SC/../metrics.log 2>&1
  $PXPY /tmp/pixel_lpips_metrics.py >> $SC/../metrics.log 2>&1
  $PXPY $SC/build_table.py >> $SC/../metrics.log 2>&1
  touch $E/METRICS_DONE
  echo "[$(date)] METRICS DONE -> N30_table.md" >> $LOG
) &

echo "[$(date)] all jobs launched" >> $LOG
wait
