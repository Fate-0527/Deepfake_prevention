#!/bin/bash
# A0 — 무제약 체제에서 스텝 수 효과 확인.
#
# STEP_TABLE.md 는 800 이 400 을 화질·CIDR 양쪽으로 지배한다고 말하지만 그건
# 예산형(eps=8 고정, 전 행 L∞=8.0) 데이터다. 무제약에서 같은지는 미측정이라
# A 단계의 스텝 수를 확정하기 전에 직접 잰다.
#
# 고정-c 격자가 아니라 A 가 실제로 쓸 이진탐색을 그대로 돌린다.
# 측정 대상: 수렴 c, L∞, PSNR. 메커니즘(출발점이 임계점)이 맞다면
# 스텝이 늘수록 더 낮은 c 로 탈출해 왜곡이 줄어야 한다.
#
# 통제: img00006108 / tau 0.95/-0.12 (현행 앵커) / VAE 항 켬 / seed 1 / r50 단독
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
SID=$(cat $E/one/id_flat.txt)

# 앞선 c 격자가 끝날 때까지 대기 (같은 GPU)
until [ -f $E/logs/CGRIDLOW_DONE ]; do sleep 30; done

echo "=== A0 스텝 프로브 시작 $(date) ==="
for ST in 400 800 1600; do
  OUT=$E/one/a0/st$ST; mkdir -p $OUT
  [ -f "$OUT/$SID.json" ] && { echo "[a0] steps=$ST 완료됨"; continue; }
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps $ST --r50_only \
    --tau_vae 0.95 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
    --bsearch 7 --c_init 32 --seed 1 \
    --sids_file $E/one/id_flat.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id_flat.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/a0_st$ST.log 2>&1
  if [ -f "$OUT/$SID.json" ]; then
    echo "[a0] steps=$ST  $(( $(date +%s)-t0 ))s  $(/data2/cache/pipeline/envs/frscore/bin/python -c "
import json; d=json.load(open('$OUT/$SID.json'))
print(f\"c={d['c']:.2f} viol={d['viol']:.4f} s_id={d['s_id']:+.3f} Linf={d['Linf']:.0f} PSNR={d['PSNR']:.2f} L2={d['L2']:.3f}\")")"
  else
    echo "[a0] steps=$ST 실패 — logs/a0_st$ST.log 확인"
  fi
done
touch $E/logs/A0_DONE
echo "A0_DONE $(date)"
