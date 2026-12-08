#!/bin/bash
# c 축의 상향 절반. 하향(62/16/4/1)은 CIDR 단조 감소가 확인됐으나
# c>62 가 CIDR 을 더 사는지는 미측정이다. τ 고정(0.95/-0.12), 단발(bsearch=0).
# 생성이 1라운드라 조건당 ~11분이라 저렴하다.
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
W=${1:-0}
while [ "$W" -gt 0 ] && kill -0 "$W" 2>/dev/null; do sleep 120; done
echo "=== c 상향 프로브 시작 $(date) ==="
for C in 250 1000; do
  OUT=$E/tau/CF$C; mkdir -p $OUT
  if [ "$(ls $OUT/*.png 2>/dev/null|wc -l)" -lt 20 ]; then
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
      --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only \
      --tau_vae 0.95 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
      --bsearch 0 --c_vae $C --c_id $C \
      --sids_file $E/pilot/ids_pilot.txt --src_img_dir $E/pilot/src256 \
      --mapping_path $E/pilot/ids_pilot.txt --out_dir $OUT --gpu 0 \
      >> $E/logs/cfloor_$C.log 2>&1
    echo "[chi] c=$C = $(ls $OUT/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
  fi
  CONDS=CF$C MODEL=klein9b  bash $E/run_tau_cidr.sh
  CONDS=CF$C MODEL=qwen2511 bash $E/run_tau_cidr.sh
done
for M in klein9b qwen2511; do
  /data2/cache/pipeline/envs/frscore/bin/python $E/score_tau_cidr.py $M CF1 CF4 CF16 CF62 CF250 CF1000 2>&1 \
    | grep -viE "^applied|^find model|^set det|warning|model ignore|tform|^ *$|json$"
done
echo "CHI_DONE $(date)"
