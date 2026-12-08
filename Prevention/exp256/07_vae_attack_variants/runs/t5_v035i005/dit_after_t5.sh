#!/bin/bash
# t5_v035i005 T5 — DiT 스왑(klein9b → qwen2511)을 공격 완료(out/main/DONE) 뒤 Blackwell 에서 돌린다.
# Blackwell 은 Max-Q 300W 라 공격과 겹쳐 돌려도 총 처리량 이득이 없다(memory blackwell-power-cap) → 순차.
# 공격 감시자가 DONE 없이 끝나면 기다리지 않고 멈춘다(원인 확인이 먼저다).
set -u
E=/data2/deepfake/exp256; R=$E/runs/t5_v035i005; CFG=$R/config.json
LOG=$R/logs/dit_chain.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
log "=== DiT 체인 대기 (PID $$) — out/main/DONE 을 기다림 ==="
SUP=$(grep -o "감시자 시작 (PID [0-9]*" $R/out/main/supervisor.log | tail -1 | grep -o "[0-9]*$")
until [ -f $R/out/main/DONE ]; do
  if ! kill -0 "$SUP" 2>/dev/null; then sleep 30; [ -f $R/out/main/DONE ] && break
    log "공격 감시자(PID $SUP)가 DONE 없이 종료 — DiT 스왑을 띄우지 않고 멈춤"; exit 1; fi
  sleep 300
done
log "공격 DONE 확인 — DiT 스왑 시작"
for m in klein9b qwen2511; do
  t0=$(date +%s)
  PYTHONNOUSERSITE=1 /data2/cache/pipeline/envs/frscore/bin/python $E/run_cidr_cells.py $CFG main $m >> $LOG 2>&1
  log "$m 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/$m/*/*.png 2>/dev/null | wc -l)개 (3조건 × 20장 = 60)"
done
log "=== DiT 체인 종료 ==="
