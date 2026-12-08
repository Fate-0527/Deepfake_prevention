#!/bin/bash
# 고정 τ 에서 c 탐색 깊이만 바꾼다. 같은 이미지, 같은 τ, 같은 스텝수.
# 바뀌는 건 bsearch 뿐이라 "탐색을 늘리면 노이즈가 주는가"에 직접 답한다.
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
for B in 1 3 5 10 20 30; do
  OUT=$E/one/D$B; mkdir -p $OUT
  [ -f "$OUT/$(cat $E/one/id.txt).png" ] && { echo "[depth] B=$B 완료됨"; continue; }
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 400 --r50_only \
    --tau_vae 0.95 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
    --bsearch $B --c_init 1000 \
    --sids_file $E/one/id.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/depth_$B.log 2>&1
  echo "[depth] bsearch=$B $(( $(date +%s)-t0 ))s"
done
echo "DEPTH_DONE $(date)"
