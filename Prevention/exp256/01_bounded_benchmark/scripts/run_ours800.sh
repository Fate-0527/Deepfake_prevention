#!/bin/bash
# Ours 800스텝 본생성 + 스왑.  사용: bash run_ours800.sh <eps>
#   tau 는 파일럿에서 재선정한 값(0.71 / -0.12), 스텝 800.
set -u
EPS=${1:-8}
E=/data2/deepfake/exp256
P=/data2/deepfake/DeepFake_Prevention/Prevention
DS=celeba
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
PY_BW='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."
COND=o800e$EPS
out=$E/prot/$DS/$COND

echo "=========== Ours 800스텝 eps=$EPS [$DS] $(date) ==========="
bash $P/swap_runners/check_pins.sh || { echo "ABORT 지문 불일치"; exit 1; }

if [ "$(ls $out/*.png 2>/dev/null|wc -l)" -lt 200 ]; then
  rsync -a -e "ssh -p 2222" $E/src256/$DS/ deepfake@BLACKWELL_HOST:/tmp/exp256/png_$DS/
  rsync -a -e "ssh -p 2222" $E/ids_$DS.txt deepfake@BLACKWELL_HOST:/tmp/exp256/ids_$DS.txt
  rsync -a -e "ssh -p 2222" $P/attack_eot_pilot.py deepfake@BLACKWELL_HOST:~/Proactive_Defense/InstantID-faceswap/attack_eot_pilot_v2.py
  $BW "rm -rf /tmp/exp256/${COND}_$DS"
  t0=$(date +%s)
  $BW "cd ~/Proactive_Defense/InstantID-faceswap && PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/instantid/bin/python attack_eot_pilot_v2.py \
       --eps $EPS.0 --eot_k 4 --eot_min 0.25 --steps 800 --r50_only \
       --tau_vae 0.71 --tau_id -0.12 \
       --sids_file /tmp/exp256/ids_$DS.txt --src_img_dir /tmp/exp256/png_$DS \
       --mapping_path /tmp/exp256/ids_$DS.txt --out_dir /tmp/exp256/${COND}_$DS --gpu 0" \
       >> $E/logs/attack_${DS}_$COND.log 2>&1
  mkdir -p $out
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/${COND}_$DS/ $out/
  echo "[prot] $COND = $(ls $out/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s)"
fi
/data2/cache/pipeline/envs/frscore/bin/python $E/check_budget.py $DS 2>/dev/null | grep -E "조건|$COND" || true

# --- 스왑
rsync -a -e "ssh -p 2222" $E/tgt256/$DS/ deepfake@BLACKWELL_HOST:/tmp/exp256/tgt_$DS/
rsync -a -e "ssh -p 2222" $E/csv/clean_$DS.csv deepfake@BLACKWELL_HOST:/tmp/exp256/pairs_$DS.csv
$BW "rm -rf /tmp/exp256/s_${COND}_$DS /tmp/exp256/swaps/$DS/$COND"
rsync -a -e "ssh -p 2222" $out/ deepfake@BLACKWELL_HOST:/tmp/exp256/s_${COND}_$DS/
$BW "python3 - <<'PY'
import csv, os
# 타깃 페어링은 데이터셋 설계(meta/pairs_celeba.csv = csv/clean_<ds>.csv)를 따른다.
# 정렬 순서로 짝지으면 전혀 다른 쌍이 되어 clean 과 비교가 불가능해진다.
PAIR=[(r['pair_id'], os.path.basename(r['target'])) for r in csv.DictReader(open('/tmp/exp256/pairs_$DS.csv'))]
with open('/tmp/exp256/bw_${COND}_$DS.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i,t in PAIR: w.writerow([i, f'/tmp/exp256/s_${COND}_$DS/{i}.png', f'/tmp/exp256/tgt_$DS/{t}'])
print('CSV', len(PAIR))
PY"
for m in klein4b klein9b qwen2511 qwen2509; do
  O=$E/swaps/$DS/$COND/$m
  [ "$(ls $O/*.png 2>/dev/null|wc -l)" -ge 200 ] && { echo "[swap] $COND/$m 완료됨"; continue; }
  case $m in
    klein4b)  CMD="KLEIN_SIZE=4b";;
    klein9b)  CMD="KLEIN_SIZE=9b";;
    qwen2511) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP'";;
    qwen2509) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP'";;
  esac
  case $m in klein*) SC=/tmp/klein_swap_pair.py;; qwen*) SC=/tmp/qwen_batch_lora_pair.py;; esac
  t0=$(date +%s)
  $BW "CUDA_VISIBLE_DEVICES=0 $CMD PAIRS_CSV=/tmp/exp256/bw_${COND}_$DS.csv OUT=/tmp/exp256/swaps/$DS/$COND/$m $PY_BW $SC" \
      >> $E/logs/swap_${DS}.log 2>&1
  mkdir -p $O
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/swaps/$DS/$COND/$m/ $O/ 2>/dev/null
  echo "[swap] $DS/$COND/$m = $(ls $O/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s) $(date +%m-%d\ %H:%M)"
done
echo "OURS800_e${EPS}_DONE $(date)"
