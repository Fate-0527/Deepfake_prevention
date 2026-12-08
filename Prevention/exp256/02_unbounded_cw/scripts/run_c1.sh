#!/bin/bash
# C1 — bounded vs 무제약 맞대결. "무제약이 L∞ 제약이 없어 더 잘 수렴하므로
# 노이즈 티가 덜 난다"는 가설의 결정적 검증.
#
# 지금까지 둘을 비교한 자료는 tau 가 달라(0.71 vs 0.95) 교란돼 있었다.
# tau 를 PDF 의 채택값 0.71/-0.12 로 맞추고, 같은 이미지·같은 스텝·같은 ID 백본에서
# 나란히 놓는다.
#
#   bounded 대조군 : tau/G3  (eps=8, 800스텝, tau 0.71/-0.12, r50_only) — 이미 존재
#   무제약        : 아래 실행 (800스텝, bsearch=7, 같은 tau)
#
# 판정 이미지는 img00024711 (섭동이 보이는 자리에 실리는 양이 최대).
set -u
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
SID=$(cat $E/one/id_hard.txt)
until [ -f $E/logs/HARD_DONE ]; do sleep 30; done

OUT=$E/one/c1/ub_t71; mkdir -p $OUT
if [ ! -f "$OUT/$SID.json" ]; then
  t0=$(date +%s)
  echo "[c1] 무제약 tau 0.71/-0.12 800스텝 시작 $(date '+%H:%M:%S')"
  CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
    --tau_vae 0.71 --tau_id -0.12 --w_vae 1.0 --w_id 1.0 \
    --bsearch 7 --c_init 32 --seed 1 \
    --sids_file $E/one/id_hard.txt --src_img_dir $E/pilot/src256 \
    --mapping_path $E/one/id_hard.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/c1_ub_t71.log 2>&1
  echo "[c1] 완료 $(( $(date +%s)-t0 ))s  $(/data2/cache/pipeline/envs/frscore/bin/python -c "
import json; d=json.load(open('$OUT/$SID.json'))
print(f\"c={d['c']:.2f} viol={d['viol']:.4f} s_vae={d['s_vae']:.3f} s_id={d['s_id']:+.3f} Linf={d['Linf']:.0f} PSNR={d['PSNR']:.2f}\")" 2>/dev/null)"
fi
touch $E/logs/C1_DONE
echo "C1_DONE $(date)"
