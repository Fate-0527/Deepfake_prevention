#!/bin/bash
# A — (tau_vae × tau_id) 2차원 격자. c 는 변수에서 뺀다 (이진탐색이 결정).
#
# 설계 근거
#   기존 tau_master 는 tau_id 를 -0.12 에 고정한 채 tau_vae 만 돌렸고, 그 결과
#   "tau_vae 를 0.80~1.05 로 풀어도 c 가 68.8->62.5 로 꿈쩍 안 한다" 였다.
#   즉 그 구간에서는 ID 제약이 c 를 독점했다. 그런데 그건 tau_id 가 매우 빡셌기
#   때문일 수 있다. tau_id 를 성공선(0.28) 쪽으로 풀면 ID 가 더는 지배하지 않고
#   VAE 가 구속 제약으로 넘어올 수 있다 — 그 교차가 이 격자의 핵심 관심사다.
#   한 축만 돌려서는 절대 보이지 않으므로 2차원으로 깐다.
#
# VAE 항을 끄지 않는다. 대신 tau_vae=1.05 를 "사실상 꺼짐" 수준으로 쓴다.
#   s_vae <= 1.0 이므로 h_vae = clamp(s_vae-1.05, min=-0.05) = -0.05 (상수) -> 기울기 0.
#   구조를 바꾸지 않고 tau 값 하나로 기여도 0 기준선을 얻으므로, 비교가 전부
#   "두 tau 의 비교" 안에서 끝난다.
#
# 통제: img00024711(가혹 판정 이미지) / 256 / seed 1 / r50 단독 / EOT k=4 min0.25 / tex_mask 0
#       w_vae = w_id = 1 / bsearch 7 / c_init 32 / steps 는 A0 로 확정
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
SID=$(cat $E/one/id_hard.txt)
STEPS=${STEPS:-800}
GPU=${GPU:-0}            # 양쪽 GPU 분담용
MARK=${MARK:-A_DONE}    # 완료 표식 (분담 시 반쪽마다 다르게)
TVS=${TVS:-"0.70 0.85 0.95 1.05"}
TIS=${TIS:-"-0.12 0.00 0.15 0.28 0.40"}

lab () { echo "$1" | sed 's/-/m/; s/\.//'; }

run () {
  local TV=$1 TI=$2
  local TAG="v$(lab $TV)_i$(lab $TI)"
  local OUT=$E/one/a/$TAG; mkdir -p $OUT
  [ -f "$OUT/$SID.json" ] && { echo "[a] $TAG 완료됨"; return; }
  local t0=$(date +%s)
  echo "[a] $TAG 시작  GPU$GPU tau_vae=$TV tau_id=$TI steps=$STEPS  $(date '+%H:%M:%S')"
  CUDA_VISIBLE_DEVICES=$GPU PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps $STEPS --r50_only \
    --tau_vae $TV --tau_id $TI --w_vae 1.0 --w_id 1.0 \
    --bsearch 7 --c_init 32 --seed 1 \
    --sids_file $E/one/id_hard.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id_hard.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/a_$TAG.log 2>&1
  if [ -f "$OUT/$SID.json" ]; then
    echo "[a] $TAG  $(( $(date +%s)-t0 ))s  $(/data2/cache/pipeline/envs/frscore/bin/python -c "
import json; d=json.load(open('$OUT/$SID.json'))
print(f\"c={d['c']:.2f} viol={d['viol']:.4f} s_vae={d['s_vae']:.3f} s_id={d['s_id']:+.3f} Linf={d['Linf']:.0f} PSNR={d['PSNR']:.2f}\")")"
  else
    echo "[a] $TAG 실패 — logs/a_$TAG.log 확인"
  fi
}

# A0 가 끝나고 STEPS 가 확정될 때까지 대기
until [ -f $E/logs/C2_DONE ]; do sleep 30; done

echo "=== A (tau_vae × tau_id) 격자 시작 $(date)  GPU$GPU  steps=$STEPS  TVS=$TVS ==="
for TV in $TVS; do
  for TI in $TIS; do
    run $TV $TI
  done
done
touch $E/logs/$MARK
echo "$MARK $(date)"
