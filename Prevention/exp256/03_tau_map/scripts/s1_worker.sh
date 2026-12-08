#!/bin/bash
# 1단계 워커. GPU 하나를 맡아 자기 큐의 조합을 순서대로 처리한다.
# - 조합 단위: 보호본 6장이 다 있으면 건너뛴다
# - 이미지 단위: 공격 스크립트가 png+json 존재 시 건너뛴다 (중단 지점부터 재개)
# - GPU 여유 부족 시 대기 (다른 작업의 메모리를 침범하지 않는다)
# 사용: s1_worker.sh <GPU번호>
set -u
G=$1
E=/data2/deepfake/exp256; P=/data2/deepfake/DeepFake_Prevention/Prevention
PY="$HOME/miniforge3/envs/instantid/bin/python"
Q=$E/s1/queue_gpu$G.txt
STEPS=800; BSEARCH=15; LR=0.003; CINIT=1000; SEED=7730; NEED=6000

log () { echo "[$(date '+%m-%d %H:%M:%S')][gpu$G] $*" >> $E/logs/s1/worker$G.log; }

log "워커 시작 (큐 $(wc -l < $Q)조합, steps=$STEPS bsearch=$BSEARCH lr=$LR)"
while read -r TAG TV TI; do
  [ -z "${TAG:-}" ] && continue
  OUT=$E/s1/$TAG
  N=$(ls $OUT/*.png 2>/dev/null | wc -l)
  if [ "$N" -ge 6 ]; then log "$TAG 완료됨 (6/6) 건너뜀"; continue; fi

  # GPU 여유 대기 — 남의 작업을 밀어내지 않는다
  while :; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G 2>/dev/null)
    [ -n "$FREE" ] && [ "$FREE" -ge "$NEED" ] && break
    log "GPU$G 여유 ${FREE:-?}MiB < ${NEED}MiB — 5분 대기"
    sleep 300
  done

  mkdir -p $OUT
  t0=$(date +%s)
  log "$TAG 시작 (tau_vae=$TV tau_id=$TI, 현재 $N/6)"
  CUDA_VISIBLE_DEVICES=$G PYTHONNOUSERSITE=1 $PY $P/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps $STEPS --r50_only \
    --tau_vae $TV --tau_id $TI --w_vae 1.0 --w_id 1.0 \
    --bsearch $BSEARCH --c_init $CINIT --lr $LR --seed $SEED \
    --sids_file $E/val/ids6.txt --src_img_dir $E/src256/celeba \
    --mapping_path $E/val/ids6.txt --out_dir $OUT --gpu 0 \
    >> $E/logs/s1/$TAG.log 2>&1
  RC=$?
  N2=$(ls $OUT/*.png 2>/dev/null | wc -l)
  log "$TAG 종료 rc=$RC $N2/6 ($(( $(date +%s)-t0 ))s)"
done < $Q
log "워커 큐 소진"
