#!/bin/bash
# C2 — bounded vs 무제약 맞대결을 스텝 사다리 전체로 확장.
#
# bounded 쪽은 tau/G* 에 이미 완비돼 있다 (tau 0.71/-0.12, r50 단독, 20장):
#   G2=200  G1=400  G3=800  G4=1600  G5=3200
# 무제약 쪽을 같은 tau·같은 스텝으로 맞춰 돌려 나란히 놓는다.
# 800 은 C1 에서 이미 돌았으므로 나머지 네 개만 채운다.
#
# 가설: 무제약은 L∞ 벽이 없어 소수 화소에 몰아줄 수 있으므로, 같은 제약을
#       훨씬 낮은 평균 섭동으로 달성한다. 판정은 지표가 아니라 그리드로 한다.
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
SID=$(cat $E/one/id_hard.txt)
until [ -f $E/logs/C1_DONE ]; do sleep 30; done

echo "=== C2 무제약 스텝 사다리 시작 $(date) ==="
for ST in 200 400 1600 3200; do
  OUT=$E/one/c2/ub_s$ST; mkdir -p $OUT
  [ -f "$OUT/$SID.json" ] && { echo "[c2] steps=$ST 완료됨"; continue; }
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps $ST --r50_only \
    --tau_vae 0.71 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
    --bsearch 7 --c_init 32 --seed 1 \
    --sids_file $E/one/id_hard.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id_hard.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/c2_s$ST.log 2>&1
  if [ -f "$OUT/$SID.json" ]; then
    echo "[c2] steps=$ST  $(( $(date +%s)-t0 ))s  $(/data2/cache/pipeline/envs/frscore/bin/python -c "
import json; d=json.load(open('$OUT/$SID.json'))
print(f\"c={d['c']:.2f} viol={d['viol']:.4f} s_vae={d['s_vae']:.3f} s_id={d['s_id']:+.3f} Linf={d['Linf']:.0f} PSNR={d['PSNR']:.2f}\")")"
  else
    echo "[c2] steps=$ST 실패 — logs/c2_s$ST.log 확인"
  fi
done
touch $E/logs/C2_DONE
echo "C2_DONE $(date)"
