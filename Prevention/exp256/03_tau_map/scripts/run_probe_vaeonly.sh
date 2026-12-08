#!/bin/bash
# VAE 단독 칸. ID 항을 가중치 0 으로 완전히 끈다(tau_id 로는 꺼지지 않는다).
#   P_V090ONLY : τ_vae 0.90, w_id=0  ← τ_vae 0.90 이 혼자 만드는 노이즈
#   P_V080ONLY : τ_vae 0.80, w_id=0  ← 한 단계 더 깊을 때의 비교
# GPU1 의 P_V095I00 이 끝나면 이어서 돈다.
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
while [ "$(ls $E/s1/P_V095I00/*.png 2>/dev/null|wc -l)" -lt 6 ]; do sleep 120; done
echo "[vaeonly] P_V095I00 완료 확인 $(date)"
run () {  # run <태그> <τ_vae>
  OUT=$E/s1/$1; mkdir -p $OUT
  [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -ge 6 ] && { echo "[vaeonly] $1 완료됨"; return; }
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
    --tau_vae $2 --tau_id -0.12 --w_vae 1.0 --w_id 0.0 \
    --bsearch 15 --c_init 1000 --lr 0.003 --seed 7730 \
    --sids_file $E/val/ids6.txt --src_img_dir $E/src256/celeba \
    --mapping_path $E/val/ids6.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/s1/$1.log 2>&1
  echo "[vaeonly] $1 = $(ls $OUT/*.png 2>/dev/null|wc -l)/6 ($(( $(date +%s)-t0 ))s)"
}
run P_V090ONLY 0.90
run P_V080ONLY 0.80
echo "VAEONLY_DONE $(date)"
