#!/bin/bash
# 중첩 c 탐색 곡선. bsearch=30 한 번을 돌리며 라운드별 러닝 최선값을 기록하면
# bsearch=1..30 각각의 결과를 같은 난수열 위에서 동시에 읽을 수 있다.
# 라운드는 독립 재시작이고 최선해가 전 라운드에 유지되므로 정확히 중첩된다.
# 난수 변동을 보려면 같은 설정을 3회 반복한다(시드 없음).
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
for R in 1 2 3; do
  OUT=$E/one/N$R; mkdir -p $OUT
  [ -f "$OUT/$(cat $E/one/id.txt).png" ] && { echo "[nested] 반복$R 완료됨"; continue; }
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 400 --r50_only \
    --tau_vae 0.95 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
    --bsearch 30 --c_init 1000 \
    --sids_file $E/one/id.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id.txt --out_dir $OUT --gpu 0 \
    > $E/logs/nested_$R.log 2>&1
  echo "[nested] 반복$R $(( $(date +%s)-t0 ))s  라운드기록 $(grep -c '\[ROUND\]' $E/logs/nested_$R.log)"
done
echo "NESTED_DONE $(date)"
