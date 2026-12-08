#!/bin/bash
# Overnight chain: finish TAU swaps -> score -> pick TAU -> run STEPS sweep -> run KAPPA sweep.
# Each stage is skipped if its outputs already exist, so this is safe to re-run.
set -u
CS=/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study
PI=/data2/cache/pipeline/envs/protect_image/bin/python
IF=/data2/cache/pipeline/envs/instantid_faceswap/bin/python
LOG=/tmp/overnight_chain.log
cd "$CS" || exit 1
say(){ echo "=== $(date '+%m-%d %H:%M:%S') $* ===" | tee -a "$LOG"; }

# ---------- 1. wait for the 132 TAU swaps ----------
say "STAGE 1: waiting for TAU swaps"
while pgrep -f "swap_tau_sweep.py" >/dev/null 2>&1; do sleep 60; done
say "STAGE 1 done: $(ls swaps_tausweep/*.png 2>/dev/null | wc -l) swaps present"

# ---------- 2. score ----------
say "STAGE 2: LPIPS"
$PI eval_tau_sweep.py --lpips >>"$LOG" 2>&1 && say "LPIPS ok" || say "LPIPS FAILED"
say "STAGE 2: ISM"
$IF eval_tau_sweep.py --ism  >>"$LOG" 2>&1 && say "ISM ok"  || say "ISM FAILED"

# ---------- 3. pick tau ----------
say "STAGE 3: pick TAU"
$PI pick_tau.py 2>&1 | tee -a "$LOG"
TAU=$($PI -c "import json;print(f\"{json.load(open('results/tau_choice.json'))['chosen_tau']:.2f}\")" 2>/dev/null)
if [ -z "$TAU" ]; then say "could not read chosen tau -> falling back to 0.25"; TAU=0.25; fi
say "STAGE 3 done: TAU=$TAU"

SRCS_A=00001,00004,00009,00017,00020,00023,00024,00028,00029,00037
SRCS_B=00040,00041,00042,00043,00048,00052,00055,00056,00057,00060

# ---------- 4. STEPS sweep (both GPUs, BSEARCH=2 to fit the night) ----------
say "STAGE 4: STEPS sweep at TAU=$TAU"
CUDA_VISIBLE_DEVICES=0 SRC=$SRCS_A TAU_FIXED=$TAU STEPS_LIST=50,100,150,200,300 BSEARCH=2 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PI attack_steps_sweep.py >>/tmp/steps_gpu0.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 SRC=$SRCS_B TAU_FIXED=$TAU STEPS_LIST=50,100,150,200,300 BSEARCH=2 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PI attack_steps_sweep.py >>/tmp/steps_gpu1.log 2>&1 &
P1=$!
wait $P0 $P1
say "STAGE 4 done: $(ls protected_stepssweep/*.png 2>/dev/null | wc -l) protected images"

# ---------- 5. KAPPA sweep ----------
say "STAGE 5: KAPPA sweep at TAU=$TAU"
CUDA_VISIBLE_DEVICES=0 SRC=$SRCS_A TAU_FIXED=$TAU KAPPA_LIST=0.01,0.05,0.10,0.20,0.40 STEPS=150 BSEARCH=2 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PI attack_kappa_sweep.py >>/tmp/kappa_gpu0.log 2>&1 &
K0=$!
CUDA_VISIBLE_DEVICES=1 SRC=$SRCS_B TAU_FIXED=$TAU KAPPA_LIST=0.01,0.05,0.10,0.20,0.40 STEPS=150 BSEARCH=2 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PI attack_kappa_sweep.py >>/tmp/kappa_gpu1.log 2>&1 &
K1=$!
wait $K0 $K1
say "STAGE 5 done: $(ls protected_kappasweep/*.png 2>/dev/null | wc -l) protected images"

say "OVERNIGHT CHAIN COMPLETE"
