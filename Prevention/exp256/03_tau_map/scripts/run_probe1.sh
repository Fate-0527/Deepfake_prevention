#!/bin/bash
# 육안 확인용 1장 프로브. 1단계와 동일 설정(steps=800 bsearch=15 lr=0.003 seed 7730).
# 1장이면 조합당 약 25분이므로 6장(2.4시간)을 돌릴 이유가 없다.
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
run () {  # run <GPU> <태그> <τ_vae> <τ_id> <w_id>
  OUT=$E/s1/$2; mkdir -p $OUT
  [ -f "$OUT/img00000028.png" ] && { echo "[p1] $2 완료됨"; return; }
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
    --tau_vae $3 --tau_id $4 --w_vae 1.0 --w_id $5 \
    --bsearch 15 --c_init 1000 --lr 0.003 --seed 7730 \
    --sids_file $E/one/id_judge.txt --src_img_dir $E/src256/celeba \
    --mapping_path $E/one/id_judge.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/s1/p1_$2.log 2>&1
  echo "[p1] $2 ($(( $(date +%s)-t0 ))s)"
}
# GPU0: VAE 단독 (ID 항 완전히 끔, w_id=0)
( run 0 P1_V095ONLY 0.95 -0.12 0.0
  run 0 P1_V090ONLY 0.90 -0.12 0.0
  run 0 P1_V080ONLY 0.80 -0.12 0.0 ) &
# GPU1: 비교군 — ID 항이 켜진 같은 τ_vae
( run 1 P1_V090I00  0.90  0.00 1.0
  run 1 P1_V095I00  0.95  0.00 1.0
  run 1 P1_V070ONLY 0.70 -0.12 0.0 ) &
wait
echo "P1_DONE $(date)"
