#!/bin/bash
# E — 1단계용: c 를 고정한 상태의 tau 격자.
#
# 기존 A 격자는 셀마다 이진탐색이 c 를 다르게 잡았다(5.0~19.0). 그래서 "c 를 통제하고
# tau 만 비교했다"고 말할 수 없다. 여기서는 c 를 고정해 그 진술이 성립하게 만든다.
#
# 고정값 선택: A 격자에서 수렴 c 의 최댓값이 19.0(tau_vae 0.70 / tau_id -0.12)이므로
#   c=20 이면 전 셀이 feasible 해야 한다. c=32 를 같이 돌려, tau 순위가 고정 c 의
#   선택에 좌우되지 않는다는 것까지 보인다. (하나만 돌리면 "c=20 이라서 그런 것
#   아니냐"는 반론에 답할 수 없다.)
#
# 통제: img00024711 / 256 / 800스텝 / seed 1 / r50 단독 / tex_mask 0 / bsearch=0
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
SID=$(cat $E/one/id_hard.txt)
GPU=${GPU:-0}
MARK=${MARK:-E_DONE}
CS=${CS:-"20"}
TVS=${TVS:-"0.70 0.85 0.95 1.05"}
TIS=${TIS:-"-0.12 0.00 0.15 0.28 0.40"}

lab () { echo "$1" | sed 's/-/m/; s/\.//'; }

echo "=== E 고정-c tau 격자 시작 $(date)  GPU$GPU  CS=$CS ==="
for C in $CS; do
  for TV in $TVS; do
    for TI in $TIS; do
      TAG="c${C}_v$(lab $TV)_i$(lab $TI)"
      OUT=$E/one/e/$TAG; mkdir -p $OUT
      [ -f "$OUT/$SID.json" ] && { echo "[e] $TAG 완료됨"; continue; }
      t0=$(date +%s)
      CUDA_VISIBLE_DEVICES=$GPU PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
        --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
        --tau_vae $TV --tau_id $TI --w_vae 1.0 --w_id 1.0 \
        --bsearch 0 --c_vae $C --c_id $C --seed 1 \
        --sids_file $E/one/id_hard.txt --src_img_dir $E/pilot/src256 \
        --mapping_path $E/one/id_hard.txt --out_dir $OUT --gpu 0 \
        >> $E/logs/e_$TAG.log 2>&1
      if [ -f "$OUT/$SID.json" ]; then
        echo "[e] $TAG  $(( $(date +%s)-t0 ))s  $(/data2/cache/pipeline/envs/frscore/bin/python -c "
import json; d=json.load(open('$OUT/$SID.json'))
ok='충족' if d['viol']<=1e-6 else 'X위반'
print(f\"{ok} viol={d['viol']:.4f} s_vae={d['s_vae']:.3f} s_id={d['s_id']:+.3f} Linf={d['Linf']:.0f} PSNR={d['PSNR']:.2f}\")")"
      else
        echo "[e] $TAG 실패 — logs/e_$TAG.log 확인"
      fi
    done
  done
done
touch $E/logs/$MARK
echo "$MARK $(date)"
