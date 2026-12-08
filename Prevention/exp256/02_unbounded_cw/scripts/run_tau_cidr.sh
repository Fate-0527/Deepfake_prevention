#!/bin/bash
# tau 후보들의 CIDR 측정. klein9b 는 가볍고(약 20GB) 빨라(2.8초/장)
# 진행 중인 벤치마크 qwen 작업(61GB)과 36GB 여유 안에서 공존한다.
set -u
E=/data2/deepfake/exp256
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
PY_BW='~/Proactive_Defense/envs/protect_image/bin/python'
M=${MODEL:-klein9b}
CONDS=${CONDS:-"clean T0 I1 I2 V2 V3"}
case $M in klein4b) CMD="KLEIN_SIZE=4b"; S=/tmp/klein_swap_pair.py;;
           klein9b) CMD="KLEIN_SIZE=9b"; S=/tmp/klein_swap_pair.py;;
           qwen2511) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors"; S=/tmp/qwen_batch_lora_pair.py;; esac

$BW "mkdir -p /tmp/exp256/tau"
rsync -a -e "ssh -p 2222" $E/pilot/tgt256/ deepfake@BLACKWELL_HOST:/tmp/exp256/tau/tgt/
for c in $CONDS; do
  SD=$E/tau/$c; [ "$c" = clean ] && SD=$E/pilot/src256
  [ "$(ls $SD/*.png 2>/dev/null|wc -l)" -ge 20 ] || { echo "[cidr] $c 자산 부족"; continue; }
  O=$E/tau_swaps/$M/$c
  [ "$(ls $O/*.png 2>/dev/null|wc -l)" -ge 20 ] && { echo "[cidr] $c/$M 완료됨"; continue; }
  $BW "rm -rf /tmp/exp256/tau/s_$c /tmp/exp256/tau/out_${M}_$c"
  rsync -a -e "ssh -p 2222" $SD/ deepfake@BLACKWELL_HOST:/tmp/exp256/tau/s_$c/
  $BW "python3 - <<'PY'
import csv, os
ids=sorted(f[:-4] for f in os.listdir('/tmp/exp256/tau/s_$c') if f.endswith('.png'))
tg=sorted(f for f in os.listdir('/tmp/exp256/tau/tgt') if f.endswith('.png'))
with open('/tmp/exp256/tau/bw_$c.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i,t in zip(ids,tg): w.writerow([i, f'/tmp/exp256/tau/s_$c/{i}.png', f'/tmp/exp256/tau/tgt/{t}'])
PY"
  t0=$(date +%s)
  # Blackwell GPU0 은 한 번에 한 스왑만. 두 큐가 메모리 가드를 동시에 통과해
  # OOM 으로 양쪽을 날리는 경합을 flock 으로 막는다.
  flock /tmp/exp256_bw_gpu0.lock \
    $BW "CUDA_VISIBLE_DEVICES=0 $CMD PAIRS_CSV=/tmp/exp256/tau/bw_$c.csv OUT=/tmp/exp256/tau/out_${M}_$c $PY_BW $S" \
      >> $E/logs/tau_cidr.log 2>&1
  mkdir -p $O
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/tau/out_${M}_$c/ $O/ 2>/dev/null
  echo "[cidr] $c/$M = $(ls $O/*.png 2>/dev/null|wc -l)/20 ($(( $(date +%s)-t0 ))s)"
done
echo "TAU_CIDR_${M}_DONE $(date)"
