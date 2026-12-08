#!/bin/bash
# 2단계 — 절벽 내부 정밀 c 격자 (육안 판정용).
#
# 0단계에서 c=4 는 섭동이 0(차분 전면 검정, s_id +0.954), c=16 은 전면 스페클로
# 터지는 on/off 전환이 확인됐다. 그 사이가 한 번도 측정되지 않았으므로 조밀하게 깐다.
#
# 모든 칸이 같은 난수를 받도록 --seed 를 고정한다. 칸 사이 차이는 오직 c 에서 온다.
# 시드를 3개 돌려 절벽 위치가 난수 때문인지 아닌지를 가린다.
#
# 이미지: img00006108 (파일럿 20장 중 가장 평탄·밝음 -> 노이즈가 가장 잘 보임)
# 고정  : tau 0.95/-0.12, 400스텝, bsearch=0, r50_only, EOT k=4
# GPU   : 0 (GPU1 의 run_nested.sh 와 충돌하지 않는다)
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
SID=$(cat $E/one/id_flat.txt)
CS=${CS:-"4 5 6 7 8 9 10 11 12 13 14 16 20 25 32"}
SEEDS=${SEEDS:-"1 2 3"}

echo "=== c 격자 시작 $(date) === 이미지 $SID"
for S in $SEEDS; do
  for C in $CS; do
    OUT=$E/one/cg/s${S}_c${C}; mkdir -p $OUT
    [ -f "$OUT/$SID.json" ] && { echo "[cg] s$S c$C 완료됨"; continue; }
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
      --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 400 --r50_only \
      --tau_vae 0.95 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
      --bsearch 0 --c_vae $C --c_id $C --seed $S \
      --sids_file $E/one/id_flat.txt --src_img_dir $E/pilot/src256 \
      --mapping_path $E/one/id_flat.txt --out_dir $OUT --gpu 0 \
      >> $E/logs/cgrid_s${S}_c${C}.log 2>&1
    if [ -f "$OUT/$SID.json" ]; then
      echo "[cg] s$S c$C  $(( $(date +%s)-t0 ))s  $(/data2/cache/pipeline/envs/frscore/bin/python -c "
import json; d=json.load(open('$OUT/$SID.json'))
print(f\"viol={d['viol']:.4f} s_id={d['s_id']:+.3f} Linf={d['Linf']:.0f} PSNR={d['PSNR']:.1f}\")")"
    else
      echo "[cg] s$S c$C 실패 ($(( $(date +%s)-t0 ))s) — logs/cgrid_s${S}_c${C}.log 확인"
    fi
  done
done
touch $E/logs/CGRID_DONE
echo "CGRID_DONE $(date)"
