#!/bin/bash
# 1장 기준 심층 c 탐색 + τ 사다리. 목적은 CIDR 이 아니라 "육안 노이즈 제거"다.
# 1장이면 라운드/스텝을 20장 때보다 훨씬 크게 쓸 수 있다:
#   bsearch=20 (수렴까지 충분), steps=400 (라운드당 L2 항이 더 오래 작동)
#   = 8000 스텝/조건, 약 16분
# τ 는 느슨한 쪽에서 조이며, 노이즈가 보이기 시작하는 지점을 찾는다.
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
G=${GPU:-1}
run () {  # run <태그> <τ_vae> <τ_id>
  OUT=$E/one/$1; mkdir -p $OUT
  [ -f "$OUT/$(cat $E/one/id.txt).png" ] && { echo "[one] $1 완료됨"; return; }
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$G PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 400 --r50_only \
    --tau_vae $2 --tau_id $3 --w_vae 1.0 --w_id 1.0 \
    --bsearch 20 --c_init 1000 \
    --sids_file $E/one/id.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/one_$1.log 2>&1
  echo "[one] $1 (τ=$2/$3) $(( $(date +%s)-t0 ))s"
}
#    태그      τ_vae  τ_id     설명
run L1_loose   1.05  -0.05   # 가장 느슨 (VAE 차단 + ID 최소)
run L2_cur     0.95  -0.12   # 현행 설정
run L3_mid     0.80  -0.20
run L4_tight   0.60  -0.30
run L5_deep    0.40  -0.40
echo "ONE_DONE $(date)"
