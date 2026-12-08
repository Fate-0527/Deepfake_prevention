#!/bin/bash
# 0.5단계: lr 결정 + steps 포화점 측정.
# 최선해가 스텝 단위로도 유지되므로 steps=1600 한 번에 1~1600 전 구간 곡선이 나온다
# (--log_steps 로 기록). 따라서 탐색 대상은 lr 뿐이다.
# tau 를 얕음/중간/깊음 3점으로 두어 최적 lr 이 tau 깊이에 따라 바뀌는지 본다.
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
run () {   # run <lr> <tag> <tau_vae> <tau_id>
  OUT=$E/one/LR_$2_$1; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 2 ] && { echo "[lr] $2 lr=$1 완료됨"; return; }
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 1600 --r50_only \
    --tau_vae $3 --tau_id $4 --w_vae 1.0 --w_id 1.0 \
    --bsearch 5 --c_init 1000 --lr $1 --log_steps 20 --seed 7730 \
    --sids_file $E/one/id2.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id2.txt --out_dir $OUT --gpu 0 \
    > $E/logs/lr_$2_$1.log 2>&1
  echo "[lr] $2 lr=$1 ($(( $(date +%s)-t0 ))s)"
}
for LR in 0.003 0.01 0.03 0.1; do
  run $LR shallow 0.95 -0.15
  run $LR mid     0.70 -0.35
  run $LR deep    0.50 -0.60
done
echo "S05_DONE $(date)"
