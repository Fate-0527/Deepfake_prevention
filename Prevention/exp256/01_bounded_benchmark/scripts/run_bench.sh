#!/bin/bash
# =============================================================================
# exp256 벤치마크 전용 스왑 (2026-09-30)
#   Ours 는 tau 재선정이 끝날 때까지 제외한다. 비교군 3종만 먼저 채운다.
#   clean / fs8 / fs12 는 이미 200장씩 완료되어 건너뛴다.
#
# 사용: bash /data2/deepfake/exp256/run_bench.sh [celeba|vgg]
# =============================================================================
set -u
DS=${1:-celeba}
E=/data2/deepfake/exp256
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
PY_BW='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

CONDS="init anti dfrap"          # Ours 제외
mkdir -p $E/logs
echo "=========== 벤치마크 스왑 [$DS] 시작 $(date) ==========="
echo "  조건: $CONDS  (clean/fs8/fs12 완료됨, ours 는 tau 재선정 대기)"

rsync -a -e "ssh -p 2222" $E/tgt256/$DS/ deepfake@BLACKWELL_HOST:/tmp/exp256/tgt_$DS/
rsync -a -e "ssh -p 2222" $E/csv/clean_$DS.csv deepfake@BLACKWELL_HOST:/tmp/exp256/pairs_$DS.csv

for cond in $CONDS; do
  SD=$E/prot/$DS/$cond
  n=$(ls $SD/*.png 2>/dev/null | wc -l)
  [ "$n" -ge 200 ] || { echo "[swap] $cond 보호본 $n장 — 건너뜀"; continue; }

  # 원격 잔여물 재사용 방지
  $BW "rm -rf /tmp/exp256/s_${cond}_$DS /tmp/exp256/swaps/$DS/$cond"
  rsync -a -e "ssh -p 2222" $SD/ deepfake@BLACKWELL_HOST:/tmp/exp256/s_${cond}_$DS/
  $BW "python3 - <<'PY'
import csv, os
# 타깃 페어링은 데이터셋 설계(meta/pairs_celeba.csv = csv/clean_<ds>.csv)를 따른다.
# 정렬 순서로 짝지으면 전혀 다른 쌍이 되어 clean 과 비교가 불가능해진다.
PAIR=[(r['pair_id'], os.path.basename(r['target'])) for r in csv.DictReader(open('/tmp/exp256/pairs_$DS.csv'))]
with open('/tmp/exp256/bw_${cond}_$DS.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i,t in PAIR: w.writerow([i, f'/tmp/exp256/s_${cond}_$DS/{i}.png', f'/tmp/exp256/tgt_$DS/{t}'])
print('CSV', len(PAIR))
PY"

  # 빠른 모델(klein)부터 돌려 조건별 결과를 일찍 확보한다
  for m in klein4b klein9b qwen2511 qwen2509; do
    O=$E/swaps/$DS/$cond/$m
    [ "$(ls $O/*.png 2>/dev/null | wc -l)" -ge 200 ] && { echo "[swap] $DS/$cond/$m 완료됨"; continue; }
    t0=$(date +%s)
    case $m in
      klein4b)  CMD="KLEIN_SIZE=4b";;
      klein9b)  CMD="KLEIN_SIZE=9b";;
      qwen2511) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP'";;
      qwen2509) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP'";;
    esac
    case $m in klein*) SCRIPT=/tmp/klein_swap_pair.py;; qwen*) SCRIPT=/tmp/qwen_batch_lora_pair.py;; esac
    $BW "CUDA_VISIBLE_DEVICES=0 $CMD PAIRS_CSV=/tmp/exp256/bw_${cond}_$DS.csv OUT=/tmp/exp256/swaps/$DS/$cond/$m $PY_BW $SCRIPT" \
        >> $E/logs/swap_${DS}.log 2>&1
    mkdir -p $O
    rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/swaps/$DS/$cond/$m/ $O/ 2>/dev/null
    echo "[swap] $DS/$cond/$m = $(ls $O/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s) $(date +%m-%d\ %H:%M)"
  done
done
echo "BENCH_${DS}_DONE $(date)"
