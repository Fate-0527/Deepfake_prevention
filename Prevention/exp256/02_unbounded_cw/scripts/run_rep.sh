#!/bin/bash
# 같은 설정을 반복 실행해 난수 변동(실행 간 분산)을 측정한다.
# 시드가 없어 라운드마다 초기화가 달라지므로, bsearch 간 차이가 라운드 효과인지
# 난수 변동인지 분산 없이는 가릴 수 없다. D5/D10/D20 을 3회씩 반복한다.
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
for B in 5 10 20; do
  for R in 1 2 3; do
    OUT=$E/one/R${B}_$R; mkdir -p $OUT
    [ -f "$OUT/$(cat $E/one/id.txt).png" ] && continue
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
      --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 400 --r50_only \
      --tau_vae 0.95 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
      --bsearch $B --c_init 1000 \
      --sids_file $E/one/id.txt --src_img_dir $E/pilot/src256 \
      --mapping_path $E/one/id.txt --out_dir $OUT --gpu 0 \
      >> $E/logs/rep_${B}_$R.log 2>&1
    echo "[rep] bsearch=$B 반복$R $(( $(date +%s)-t0 ))s"
  done
done
echo "REP_DONE $(date)"
