#!/bin/bash
# D — 비가시성 전용 실험. CIDR 은 임계값 위로 나온다는 전제 하에, "얼마나 안 보이는가"에 집중.
#
#   D1  tex_mask 축 : 제약을 건드리지 않고 섭동을 평탄한 피부에서 질감 쪽으로 재배치한다.
#                     방어와 맞바꾸지 않는 유일한 축. 구현은 돼 있었으나 한 번도 안 돌았다.
#   D2  tau_id 확장 : 현재 격자가 0.40 에서 끝나는데 거기서도 아직 깨끗해지는 중이라 끝을 본다.
#
# 주의: tex_mask 는 가장 효율 좋은 자리를 비싸게 만들므로 같은 제약에 총 섭동량이
#       늘 수 있다. L2/PSNR 이 나빠지면서 눈에는 덜 보이는 게 정상적으로 나올 수 있다.
#       따라서 수치로 기각하면 안 되고 그리드로 판정해야 한다.
#
# 통제: img00024711 / 256 / 800스텝 / seed 1 / r50 단독 / bsearch 7 / c_init 32
#       c 는 이진탐색이 결정 — 사람이 안 건드린다
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
SID=$(cat $E/one/id_hard.txt)
GPU=${GPU:-0}
MARK=${MARK:-D_DONE}
JOBS=${JOBS:-""}        # "TAG:tau_id:tex_mask" 꼴을 공백으로 구분

run () {
  local TAG=$1 TI=$2 TM=$3
  local OUT=$E/one/d/$TAG; mkdir -p $OUT
  [ -f "$OUT/$SID.json" ] && { echo "[d] $TAG 완료됨"; return; }
  local t0=$(date +%s)
  echo "[d] $TAG 시작  GPU$GPU tau_id=$TI tex_mask=$TM  $(date '+%H:%M:%S')"
  CUDA_VISIBLE_DEVICES=$GPU PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
    --tau_vae 0.95 --tau_id $TI --w_vae 1.0 --w_id 1.0 --tex_mask $TM \
    --bsearch 7 --c_init 32 --seed 1 \
    --sids_file $E/one/id_hard.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id_hard.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/d_$TAG.log 2>&1
  if [ -f "$OUT/$SID.json" ]; then
    echo "[d] $TAG  $(( $(date +%s)-t0 ))s  $(/data2/cache/pipeline/envs/frscore/bin/python -c "
import json; d=json.load(open('$OUT/$SID.json'))
print(f\"c={d['c']:.2f} viol={d['viol']:.4f} s_id={d['s_id']:+.3f} Linf={d['Linf']:.0f} PSNR={d['PSNR']:.2f} L2={d['L2']:.3f}\")")"
  else
    echo "[d] $TAG 실패 — logs/d_$TAG.log 확인"
  fi
}

echo "=== D 시작 $(date)  GPU$GPU ==="
for J in $JOBS; do
  IFS=':' read -r TAG TI TM <<< "$J"
  run "$TAG" "$TI" "$TM"
done
touch $E/logs/$MARK
echo "$MARK $(date)"
