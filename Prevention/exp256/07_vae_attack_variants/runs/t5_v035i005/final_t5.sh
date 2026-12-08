#!/bin/bash
# t5_v035i005 — 모든 공격·스왑이 끝나면 채점(0~3줄, CPU) → 보고서(PSR·짝지은 ΔISM CI) → 5열 그리드(정본 tools/make_grid5.py) → 메일.
# tau_lo256/final_chain2.sh 를 20장에 맞춘 복사본.
# 기다리는 조건 (5분마다):
#   out/main/DONE  ·  DiT 체인 로그에 '체인 종료' 또는 '멈춤'  ·  swap_t5 작업자 0·1·cpu 의 마지막 표식이 '종료'
#   · 잠금은 있는데 출력도 포기 기록(fails≥3)도 없는 (모델, 조건, 장) = 아직 도는 중 → 없어야 한다
# 출력: results/t5_v035i005/{prot,swap_<모델>}.csv, results/t5_v035i005.{md,json}, runs/t5_v035i005/{RESULT.json,grids/}
#       — 이미 있으면 각 스크립트가 거부한다(덮어쓰기 없음).
set -u
E=/data2/deepfake/exp256; R=$E/runs/t5_v035i005; RES=$E/results; D=$RES/t5_v035i005
PY=/data2/cache/pipeline/envs/frscore/bin/python
MODELS="simswap blendswap uniface instantid diffswap diffface qwen2511 klein9b"
LOG=$R/logs/final_t5.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
last_mark () { grep -E "=== swap_t5 (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
inflight () { local n=0 L b m c s
  for L in $R/locks/*__*__*; do [ -d "$L" ] || continue
    b=$(basename $L); m=${b%%__*}; s=${b##*__}; c=${b#*__}; c=${c%__*}
    [ -s $R/swaps/$m/$c/$s.png ] && continue
    [ "$(cat $R/locks/fails_$b 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n+1)); done; echo $n; }
log "=== 최종 체인 대기 (PID $$) ==="
T0=$(date +%s)
while :; do
  atk=0; [ -f $R/out/main/DONE ] && atk=1
  dit=0; grep -qE "DiT 체인 종료|멈춤" $R/logs/dit_chain.log 2>/dev/null && dit=1
  wk=0; last_mark $R/logs/swap_t5_0.log && last_mark $R/logs/swap_t5_1.log && last_mark $R/logs/swap_t5_cpu.log && wk=1
  inf=$(inflight)
  [ $atk -eq 1 ] && [ $dit -eq 1 ] && [ $wk -eq 1 ] && [ "$inf" -eq 0 ] && break
  if [ $(( $(date +%s) - T0 )) -gt 72000 ]; then log "20시간 넘게 미완(atk=$atk dit=$dit wk=$wk 진행중=$inf) — 중단"; exit 1; fi
  sleep 300
done
log "공격·스왑 완료 확인 — 채점 시작"
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_t5.py test >> $R/logs/score_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_test.log | tail -1) (logs/score_test.log)"
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_t5.py prot $D/prot.csv >> $R/logs/score_prot.log 2>&1 &
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_t5.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
wait
for f in prot $(for m in $MODELS; do echo swap_$m; done); do [ -f $D/$f.csv ] || { log "채점 산출 없음: $f.csv — 중단"; exit 1; }; done
log "채점 완료 — 보고서"
$PY -I report_t5.py $RES/t5_v035i005.md >> $R/logs/report.log 2>&1 || { log "보고서 실패 — logs/report.log"; exit 1; }
log "보고서 완료 — 그리드(5열 정본)"
M=$(echo $MODELS | tr ' ' ',')
$PY -I $E/tools/make_grid5.py --preset runlocal --run t5_v035i005 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows image --models $M --conds "V035_I005:τ 0.35/0.05 (후보),V065_I065:τ 0.65/0.65 (기준)" \
  --annot $R/RESULT.json --out $R/grids >> $R/logs/grid.log 2>&1 || { log "그리드(모델별) 실패"; exit 1; }
$PY -I $E/tools/make_grid5.py --preset runlocal --run t5_v035i005 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows model --models $M --conds "V035_I005:τ 0.35/0.05 (후보)" \
  --annot $R/RESULT.json --out $R/grids >> $R/logs/grid.log 2>&1 || { log "그리드(장별) 실패"; exit 1; }
log "그리드 $(ls $R/grids/*.png | wc -l)장 — 메일"
mkdir -p $R/grids/mail
$PY -I -c "
import glob, os
from PIL import Image
for p in sorted(glob.glob('$R/grids/grid5_*_V035_I005.png')):
    im = Image.open(p).convert('RGB'); im = im.resize((im.width * 3 // 4, im.height * 3 // 4), Image.LANCZOS)
    im.save('$R/grids/mail/' + os.path.basename(p)[:-4] + '.jpg', quality=82)
" >> $R/logs/grid.log 2>&1
A=$(ls $R/grids/mail/*.jpg 2>/dev/null)
PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/instantid/bin/python $E/tools/notify_mail_attach.py \
  "[exp256] T5 τ 0.35/0.05 20장×8모델 결과 — 지표·그리드" $RES/t5_v035i005.md $A >> $R/logs/mail.log 2>&1
log "=== 최종 체인 종료 ==="
