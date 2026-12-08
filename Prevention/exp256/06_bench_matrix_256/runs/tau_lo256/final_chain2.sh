#!/bin/bash
# tau_lo256 T4 (final_chain.sh 사본, 11-11 23:5x: 메일 첨부에 metrics_family 추가) — 모든 스왑이 끝나면 채점(1군·2·3군) → 그리드 → 보고서 → 메일(그리드 첨부, 사용자 육안 판정 요청).
# 기다리는 조건 (5분마다):
#   DiT 체인 로그에 '체인 종료' 또는 '멈춤'  ·  swap_lo 작업자 0·cpu 의 마지막 표식이 '종료'
#   · 잠금은 있는데 출력도 포기 기록(fails≥3)도 없는 (모델, 조건) = 다른 작업자(GPU1)가 돌리는 중 → 없어야 한다
# 출력: results/tau_lo256_g1.*, results/tau_lo256_g23.*, results/tau_lo256.md, runs/tau_lo256/grids/ — 이미 있으면 각 스크립트가 거부.
set -u
E=/data2/deepfake/exp256; R=$E/runs/tau_lo256; RES=$E/results
LOG=$R/logs/final_chain.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
last_mark () { grep -E "=== swap_lo (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
inflight () { local n=0 L m c
  for L in $R/locks/*__*; do [ -d "$L" ] || continue
    m=$(basename $L); c=${m#*__}; m=${m%%__*}
    [ -s $R/swaps/$m/$c/img00000025.png ] && continue
    [ "$(cat $R/locks/fails_${m}__$c 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n+1)); done; echo $n; }
log "=== 최종 체인 대기 (PID $$) ==="
T0=$(date +%s)
while :; do
  dit=0; grep -qE "DiT 체인 종료|멈춤" $R/logs/dit_chain.log 2>/dev/null && dit=1
  wk=0; last_mark $R/logs/swap_lo_0.log && last_mark $R/logs/swap_lo_cpu.log && wk=1
  inf=$(inflight)
  [ $dit -eq 1 ] && [ $wk -eq 1 ] && [ "$inf" -eq 0 ] && break
  if [ $(( $(date +%s) - T0 )) -gt 72000 ]; then log "20시간 넘게 미완(dit=$dit wk=$wk 진행중=$inf) — 중단"; exit 1; fi
  sleep 300
done
log "스왑 완료 확인 — 채점 시작"
cd $R
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/comfy/bin/python -I score_lo_g1.py $RES/tau_lo256_g1 >> $R/logs/score_g1.log 2>&1 || { log "1군 채점 실패 — logs/score_g1.log"; exit 1; }
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 /data2/cache/pipeline/envs/frscore/bin/python -I score_lo_g23.py $RES/tau_lo256_g23 >> $R/logs/score_g23.log 2>&1 || { log "2·3군 채점 실패 — logs/score_g23.log"; exit 1; }
PYTHONNOUSERSITE=1 /data2/cache/pipeline/envs/frscore/bin/python -I make_lo_grid.py $RES/tau_lo256_g1.json $R/grids >> $R/logs/grid.log 2>&1 || { log "그리드 실패"; exit 1; }
python3 report_lo.py $RES/tau_lo256_g1.json $RES/tau_lo256_g23.json $RES/tau_lo256.md >> $R/logs/report.log 2>&1 || { log "보고서 실패"; exit 1; }
log "채점·그리드·보고서 완료 — 메일"
mkdir -p $R/grids/mail
PYTHONNOUSERSITE=1 /data2/cache/pipeline/envs/frscore/bin/python -I -c "
import glob,os
from PIL import Image
for p in sorted(glob.glob('$R/grids/*.png')):
    Image.open(p).convert('RGB').save('$R/grids/mail/'+os.path.basename(p)[:-4]+'.jpg', quality=85)
" >> $R/logs/grid.log 2>&1
A=$(ls $R/grids/mail/metrics_family.jpg $R/grids/mail/cidr_family.jpg $R/grids/mail/prot_zoom.jpg $R/grids/mail/prot_full.jpg $R/grids/mail/prot_diff.jpg $R/grids/mail/swap_*.jpg 2>/dev/null)
PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/instantid/bin/python $E/tools/notify_mail_attach.py \
  "[exp256] τ 경계 파일럿(256, 1장×8모델) 결과 — 육안 판정 요청" $RES/tau_lo256.md $A >> $R/logs/mail.log 2>&1
log "=== 최종 체인 종료 ==="
