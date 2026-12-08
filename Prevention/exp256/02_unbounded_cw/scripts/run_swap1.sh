#!/bin/bash
# 조건 1개 × 모델 목록 스왑.  사용: run_swap1.sh <cond> <model...>
set -u
COND=$1; shift
E=/data2/deepfake/exp256; DS=celeba
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
PY_BW='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."
SD=$E/prot/$DS/$COND
[ "$(ls $SD/*.png 2>/dev/null|wc -l)" -ge 200 ] || { echo "[swap] $COND 보호본 부족 — 건너뜀"; exit 0; }
rsync -a -e "ssh -p 2222" $E/tgt256/$DS/ deepfake@BLACKWELL_HOST:/tmp/exp256/tgt_$DS/
rsync -a -e "ssh -p 2222" $E/csv/pairs_design_$DS.csv deepfake@BLACKWELL_HOST:/tmp/exp256/pairs_design_$DS.csv
$BW "rm -rf /tmp/exp256/s_${COND}_$DS"
rsync -a -e "ssh -p 2222" $SD/ deepfake@BLACKWELL_HOST:/tmp/exp256/s_${COND}_$DS/
$BW "python3 - <<'PY'
import csv, os
# 타깃 페어링은 데이터셋 설계(csv/clean_<ds>.csv)를 따른다. 정렬 zip 금지.
PAIR=[(r['pair_id'], os.path.basename(r['target'])) for r in csv.DictReader(open('/tmp/exp256/pairs_design_$DS.csv'))]
with open('/tmp/exp256/bw_${COND}_$DS.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i,t in PAIR: w.writerow([i, f'/tmp/exp256/s_${COND}_$DS/{i}.png', f'/tmp/exp256/tgt_$DS/{t}'])
print('CSV', len(PAIR))
PY"
for m in "$@"; do
  O=$E/swaps/$DS/$COND/$m
  [ "$(ls $O/*.png 2>/dev/null|wc -l)" -ge 200 ] && { echo "[swap] $COND/$m 완료됨"; continue; }
  case $m in
    klein4b)  CMD="KLEIN_SIZE=4b"; SC=/tmp/klein_swap_pair.py;;
    klein9b)  CMD="KLEIN_SIZE=9b"; SC=/tmp/klein_swap_pair.py;;
    qwen2511) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP'"; SC=/tmp/qwen_batch_lora_pair.py;;
    qwen2509) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP'"; SC=/tmp/qwen_batch_lora_pair.py;;
  esac
  # 모델별 최소 요구 메모리. 다른 사용자 작업과 겹쳐 OOM 나지 않도록 확보될 때까지 기다린다.
  case $m in klein4b) NEED=30000;; klein9b) NEED=40000;; *) NEED=50000;; esac
  while :; do
    FREE=$($BW 'nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits' 2>/dev/null | tr -d '\r')
    [ -n "$FREE" ] && [ "$FREE" -ge "$NEED" ] && break
    echo "  [대기] $COND/$m — 여유 ${FREE}MiB < 필요 ${NEED}MiB  $(date +%H:%M)"
    sleep 300
  done
  $BW "rm -rf /tmp/exp256/swaps/$DS/$COND/$m"
  t0=$(date +%s)
  $BW "CUDA_VISIBLE_DEVICES=0 $CMD PAIRS_CSV=/tmp/exp256/bw_${COND}_$DS.csv OUT=/tmp/exp256/swaps/$DS/$COND/$m $PY_BW $SC" >> $E/logs/swap_$DS.log 2>&1
  mkdir -p $O
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/swaps/$DS/$COND/$m/ $O/ 2>/dev/null
  echo "[swap] $DS/$COND/$m = $(ls $O/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s) $(date +%m-%d\ %H:%M)"
  /data2/cache/pipeline/envs/frscore/bin/python $E/verify_pairing.py $COND $m 30 || { echo "[ABORT] $COND/$m 페어링 불일치 — 중단"; exit 1; }
done
