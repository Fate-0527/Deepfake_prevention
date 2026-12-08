#!/bin/bash
# 판정 이미지 교체 후 c 격자 재측정 — img00024711.
#
# img00006108 은 흰 배경의 측면 인물이라 평탄도 지표가 배경에 속았고, 실제로
# 어떤 c 에서도 노이즈가 안 보여 육안 판정이 불가능했다. 섭동이 "보이는 자리
# (평탄·중간톤 피부)"에 실리는 절대량으로 다시 재서 img00024711 을 골랐다.
#
# 기존 CF 자산(200스텝)에서 이 이미지는 c=16 부터 이마에 얼룩이 보인다(PSNR 44.1).
# 스텝을 늘리면 더 낮은 c 로 같은 제약을 만족해 노이즈가 줄어야 한다 — 그걸 잰다.
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
SID=$(cat $E/one/id_hard.txt)
until [ -f $E/logs/A0_DONE ]; do sleep 30; done

run () {
  local ST=$1 C=$2
  local OUT=$E/one/hard/st${ST}_c${C}; mkdir -p $OUT
  [ -f "$OUT/$SID.json" ] && { echo "[hard] st$ST c$C 완료됨"; return; }
  local t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps $ST --r50_only \
    --tau_vae 0.95 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
    --bsearch 0 --c_vae $C --c_id $C --seed 1 \
    --sids_file $E/one/id_hard.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id_hard.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/hard_st${ST}_c${C}.log 2>&1
  [ -f "$OUT/$SID.json" ] && echo "[hard] st$ST c$C  $(( $(date +%s)-t0 ))s  $(/data2/cache/pipeline/envs/frscore/bin/python -c "
import json; d=json.load(open('$OUT/$SID.json'))
print(f\"viol={d['viol']:.4f} s_id={d['s_id']:+.3f} Linf={d['Linf']:.0f} PSNR={d['PSNR']:.2f}\")")" \
    || echo "[hard] st$ST c$C 실패"
}

echo "=== 가혹 이미지 c 격자 시작 $(date) === $SID"
for C in 4 6 8 10 12 14 16 20 25 32; do run 400 $C; done
for C in 6 8 10 12 16;             do run 800 $C; done
touch $E/logs/HARD_DONE
echo "HARD_DONE $(date)"
