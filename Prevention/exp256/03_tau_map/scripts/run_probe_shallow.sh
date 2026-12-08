#!/bin/bash
# τ_vae 얕은 구간 프로브. 1단계와 완전히 동일한 설정(steps/bsearch/lr/seed/6장).
#   P_V090I00 : τ_vae 0.90, τ_id  0.00  ← 요청받은 칸
#   P_V095I00 : τ_vae 0.95, τ_id  0.00  ← VAE 항이 켜지는 가장 얕은 지점
#   P_V090IP50: τ_vae 0.90, τ_id +0.50  ← ID 항을 거의 끄고 VAE 0.90 단독 기여만 봄
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
run () {  # run <GPU> <태그> <τ_vae> <τ_id>
  OUT=$E/s1/$2; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 6 ] && { echo "[probe] $2 완료됨"; return; }
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
    --tau_vae $3 --tau_id $4 --w_vae 1.0 --w_id 1.0 \
    --bsearch 15 --c_init 1000 --lr 0.003 --seed 7730 \
    --sids_file $E/val/ids6.txt --src_img_dir $E/src256/celeba \
    --mapping_path $E/val/ids6.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/s1/$2.log 2>&1
  echo "[probe] $2 = $(ls $OUT/*.png 2>/dev/null|wc -l)/6 ($(( $(date +%s)-t0 ))s)"
}
( run 0 P_V090I00  0.90  0.00 ; run 0 P_V090IP50 0.90  0.50 ) &
( run 1 P_V095I00  0.95  0.00 ) &
wait
echo "PROBE_DONE $(date)"
