#!/bin/bash
# [B] 256 × CMUA — 로컬 6모델. 보호본 prot/celeba/cmua (prot_cmua256.py, L∞ 6).
# 각 자원의 현행 드라이버(PID 고정)가 끝난 뒤 이어서 실행. 출력은 A1/A2 트리의 <model>/cmua.
set -u
E=/data2/deepfake/exp256; A1=$E/runs/a1_256gan; A2=$E/runs/a2_256diff; B=$E/runs/b_256cmua
RUN=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
SD=$E/prot/celeba/cmua; C=cmua
cnt () { ls "$1"/*.png 2>/dev/null | wc -l; }
waitpid () { while kill -0 $1 2>/dev/null; do sleep 60; done; }
log () { echo "[B/$1] $(cnt $2)/200장  $3초  $(date '+%m-%d %H:%M')"; }
echo "=== B 로컬 시작 $(date) ==="
( ts=$(date +%s); O=$A1/swaps/simswap/$C; mkdir -p $O; cd $RUN
  env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=$A1/pairs.csv OUT=$O SRC_OVERRIDE_DIR=$SD \
    $HOME/miniforge3/envs/simswap/bin/python swap_simswap_pair.py >> $A1/logs/simswap.log 2>&1
  log simswap $O $(( $(date +%s)-ts ))
  ts=$(date +%s); O=$A1/swaps/blendswap/$C; ST=$A1/stage/blendswap/$C; mkdir -p $O $ST
  env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=$A1/pairs.csv STAGE=$ST SRC_OVERRIDE_DIR=$SD \
    $HOME/miniforge3/envs/instantid/bin/python $A1/prep_blendswap_pairs_det.py >> $A1/logs/blendswap.log 2>&1
  env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 STAGE=$ST OUT=$O \
    $HOME/miniforge3/envs/blendface/bin/python swap_blendswap_pair.py >> $A1/logs/blendswap.log 2>&1
  log blendswap $O $(( $(date +%s)-ts )) ) &
( waitpid 2061684; ts=$(date +%s); O=$A2/swaps/uniface/$C; mkdir -p $O; cd $RUN
  env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=$A2/pairs.csv OUT=$O SRC_OVERRIDE_DIR=$SD \
    $HOME/miniforge3/envs/facefusion/bin/python swap_uniface_pair.py >> $A2/logs/uniface.log 2>&1
  log uniface $O $(( $(date +%s)-ts )) ) &
( waitpid 2060735; ts=$(date +%s); O=$A1/swaps/instantid/$C; mkdir -p $O; cd $IID
  env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 IID_SEED=0 PAIRS_CSV=$A1/pairs.csv OUT=$O SRC_OVERRIDE_DIR=$SD \
    /data2/cache/pipeline/envs/instantid_official/bin/python $A1/swap_instantid_pair_seed_fast.py >> $A1/logs/instantid.log 2>&1
  log instantid $O $(( $(date +%s)-ts )) ) & P3=$!
( waitpid 2086832; ts=$(date +%s); bash $A2/driver_diffswap_cond.sh 1 $C
  log diffswap $A2/swaps/diffswap/$C $(( $(date +%s)-ts )) ) & P4=$!
# GPU1 이 비면(InstantID·DiffSwap 끝) DiffFace 2번째 작업자(cmua 포함) 투입
wait $P3 $P4
echo "[B] GPU1 비움 — DiffFace 작업자(gpu1, cmua 포함) 투입 $(date '+%m-%d %H:%M')"
( cd $A2 && setsid nohup bash dff_worker2.sh 1 >> logs_driver.log 2>&1 < /dev/null & )
wait
echo "=== B 로컬 종료(DiffFace 제외) $(date) ==="
