#!/bin/bash
# 생성 → 스왑 → 채점을 한 번에. 수동 단계에서 시간을 버리지 않도록 묶었다.
# 사용: bash run_pipeline.sh <TAG> <tau_vae> <tau_id> [steps] [bsearch]
set -u
TAG=$1; TV=$2; TI=$3; WV=${4:-1.0}; WI=${5:-1.0}; ST=${6:-200}; BS=${7:-5}; CI=${8:-1000}
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
OUT=$E/tau/$TAG; mkdir -p $OUT

# ---- 1) 보호본 생성
if [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -lt 20 ]; then
  t0=$(date +%s)
  echo "[1/3] $TAG 생성 시작 $(date '+%H:%M:%S')  무제약 τ=$TV/$TI w=$WV:$WI steps=$ST bsearch=$BS c_init=$CI"
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps $ST --r50_only \
    --tau_vae $TV --tau_id $TI --w_vae $WV --w_id $WI --bsearch $BS --c_init $CI \
    --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/tau_$TAG.log 2>&1
  echo "[1/3] $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
fi
[ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 20 ] || { echo "[ABORT] $TAG 생성 실패"; exit 1; }

# ---- 2) 스왑 (CIDR 측정용)
echo "[2/3] $TAG 스왑 $(date '+%H:%M:%S')"
CONDS=$TAG MODEL=klein9b  bash $E/run_tau_cidr.sh
CONDS=$TAG MODEL=qwen2511 bash $E/run_tau_cidr.sh

# ---- 3) 채점 (화질 + CIDR)
echo "[3/3] $TAG 채점 $(date '+%H:%M:%S')"
for M in klein9b qwen2511; do
  /data2/cache/pipeline/envs/frscore/bin/python $E/score_tau_cidr.py $M $TAG 2>&1 \
    | grep -viE "^applied|^find model|^set det|warning|model ignore|tform|^ *$|json$"
done
echo "PIPELINE_${TAG}_DONE $(date)"
