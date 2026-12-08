#!/bin/bash
# tau_id_070 스왑 — 8조건(clean + 7칸) × 1장 × DiT 4모델
set -u
E=/data2/deepfake/exp256; L=$E/runs/tau_id_070
BW="ssh -p 2222 -o ConnectTimeout=30 deepfake@BLACKWELL_HOST"
RSH="ssh -p 2222"
H=deepfake@BLACKWELL_HOST
PY_BW='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."
ID=img00000002; TGT=$E/tgt256/celeba/img00029997.png
CONDS="clean V065_I065 V070_I070 V070_I050 V070_I035 V070_I020 V070_I000 V070_Im020"
R=/tmp/ti070

# --- 스테이징 ---
rm -rf $L/stage; mkdir -p $L/stage/src $L/stage/tgt
cp "$TGT" $L/stage/tgt/
: > $L/stage/pairs.csv; echo "pair_id,source,target" >> $L/stage/pairs.csv
MISS=0
for c in $CONDS; do
  if [ "$c" = clean ]; then S=$E/src256/celeba/$ID.png; else S=$L/out/main/$c/$ID.png; fi
  if [ ! -f "$S" ]; then echo "[스왑] 누락: $c ($S)"; MISS=1; continue; fi
  cp "$S" $L/stage/src/${ID}__${c}.png
  echo "${ID}__${c},$R/src/${ID}__${c}.png,$R/tgt/$(basename $TGT)" >> $L/stage/pairs.csv
done
N=$(( $(wc -l < $L/stage/pairs.csv) - 1 ))
echo "[스왑] 조건 $N 개 스테이징 (누락 플래그 $MISS)"
[ "$N" -ge 2 ] || { echo "[스왑] 조건 부족 — 중단"; exit 1; }

$BW "rm -rf $R && mkdir -p $R/out"
rsync -a -e "$RSH" $L/stage/ $H:$R/

for m in qwen2509 qwen2511 klein4b klein9b; do
  O=$L/swaps/$m
  [ "$(ls $O/*.png 2>/dev/null|wc -l)" -ge "$N" ] && { echo "[스왑] $m 완료됨"; continue; }
  case $m in
    klein4b)  CMD="KLEIN_SIZE=4b"; SC=/tmp/klein_swap_pair.py; NEED=30000;;
    klein9b)  CMD="KLEIN_SIZE=9b"; SC=/tmp/klein_swap_pair.py; NEED=40000;;
    qwen2511) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP'"; SC=/tmp/qwen_batch_lora_pair.py; NEED=50000;;
    qwen2509) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP'"; SC=/tmp/qwen_batch_lora_pair.py; NEED=50000;;
  esac
  # 다른 작업 메모리를 침범하지 않도록 여유가 확보될 때까지 대기
  while :; do
    FREE=$($BW 'nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits' 2>/dev/null | tr -d '\r')
    [ -n "$FREE" ] && [ "$FREE" -ge "$NEED" ] && break
    echo "  [대기] $m — 여유 ${FREE}MiB < 필요 ${NEED}MiB  $(date +%H:%M)"; sleep 180
  done
  t0=$(date +%s)
  $BW "rm -rf $R/out/$m; CUDA_VISIBLE_DEVICES=0 $CMD PAIRS_CSV=$R/pairs.csv OUT=$R/out/$m $PY_BW $SC" >> $L/logs/swap.log 2>&1
  mkdir -p $O
  rsync -a -e "$RSH" $H:$R/out/$m/ $O/ 2>/dev/null
  echo "[스왑] $m = $(ls $O/*.png 2>/dev/null|wc -l)/$N ($(( $(date +%s)-t0 ))s) $(date '+%m-%d %H:%M')"
done
echo "[스왑] 전체 완료 $(date '+%m-%d %H:%M')"
