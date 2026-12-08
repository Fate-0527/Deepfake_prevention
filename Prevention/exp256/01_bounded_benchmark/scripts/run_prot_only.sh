#!/bin/bash
# 보호본만 생성 (스왑 제외). 가벼워서(약 4GB) 다른 스왑 작업과 병렬 실행 가능.
set -u
EPS=${1:-12}; DS=celeba
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
COND=o800e$EPS; out=$E/prot/$DS/$COND
echo "[prot-only] $COND 시작 $(date '+%H:%M:%S')"
rsync -a -e "ssh -p 2222" $E/src256/$DS/ deepfake@BLACKWELL_HOST:/tmp/exp256/png_$DS/
rsync -a -e "ssh -p 2222" $E/ids_$DS.txt deepfake@BLACKWELL_HOST:/tmp/exp256/ids_$DS.txt
t0=$(date +%s)
# 기존 출력은 건너뛰고 이어서 돈다(attack_eot_pilot.py:319)
$BW "cd ~/Proactive_Defense/InstantID-faceswap && PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/instantid/bin/python attack_eot_pilot_v2.py \
     --eps $EPS.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only --tau_vae 0.71 --tau_id -0.12 \
     --sids_file /tmp/exp256/ids_$DS.txt --src_img_dir /tmp/exp256/png_$DS \
     --mapping_path /tmp/exp256/ids_$DS.txt --out_dir /tmp/exp256/${COND}_$DS --gpu 0" \
     >> $E/logs/attack_${DS}_$COND.log 2>&1
mkdir -p $out
rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/${COND}_$DS/ $out/
echo "[prot] $COND = $(ls $out/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s)"
/data2/cache/pipeline/envs/frscore/bin/python $E/check_budget.py $DS 2>/dev/null | grep -E "조건|$COND"
echo "PROT_${COND}_DONE $(date)"
