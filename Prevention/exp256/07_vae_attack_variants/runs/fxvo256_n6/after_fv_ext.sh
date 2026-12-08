#!/bin/bash
# fxvo256_n6 확장 — FV010(FLUX VAE 단독)이 다른 모델로 전이되는가. after_fv.sh(klein) 끝난 뒤:
# qwen2511 DiT 스왑(Blackwell) → 'DiT 끝' 표식(fxid256_n6 공격 러너가 이걸 기다림) → GAN·Diff 작업자(swap_fv.sh 0·1·cpu) 종료 대기
# → 채점(score_fvx, CPU, results/fxvo256_n6/swap_<모델>.csv) → 표(cmp6_fluxid/fv_all: FaceShield ε12 · FX010 · FV010, 6장 9모델) → 메일.
set -u
E=/data2/deepfake/exp256; R=$E/runs/fxvo256_n6; CFG=$R/config.json; D=$E/results/fxvo256_n6; C6=$E/results/cmp6_fluxid
PY=/data2/cache/pipeline/envs/frscore/bin/python; MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
CPY=/home/deepfake/miniforge3/envs/comfy/bin/python
MODELS="simswap blendswap uniface instantid diffswap diffface qwen2511"
LOG=$R/logs/after_fv_ext.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
bw_busy () { ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST 'nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l' </dev/null 2>/dev/null; }
last_mark () { grep -E "=== swap_fv (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
inflight () { local n=0 L b m c s
  for L in $R/locks/*__*__*; do [ -d "$L" ] || continue
    b=$(basename $L); m=${b%%__*}; s=${b##*__}; c=${b#*__}; c=${c%__*}
    [ -s $R/swaps/$m/$c/$s.png ] && continue
    [ "$(cat $R/locks/fails_$b 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n+1)); done; echo $n; }
log "=== 확장 체인 대기 (PID $$) — after_fv.sh 종료 ==="
until grep -q "후속 체인 종료" $R/logs/after_fv.log 2>/dev/null || ! pgrep -f "^bash after_fv.sh$" >/dev/null; do sleep 60; done
log "after_fv 종료 확인 — qwen2511 DiT"
until [ "$(bw_busy)" = "0" ]; do log "Blackwell 사용 중 — 5분 뒤 재확인"; sleep 300; done
t0=$(date +%s); PYTHONNOUSERSITE=1 $PY $E/run_cidr_cells.py $CFG main qwen2511 >> $LOG 2>&1
log "qwen2511 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/qwen2511/*/*.png 2>/dev/null | wc -l)개 (clean 사본 6 + FV010 6)"
log "DiT 끝"
T0=$(date +%s)
until last_mark $R/logs/swap_fv_0.log && last_mark $R/logs/swap_fv_1.log && last_mark $R/logs/swap_fv_cpu.log && [ "$(inflight)" -eq 0 ]; do
  [ $(( $(date +%s) - T0 )) -gt 43200 ] && { log "GAN·Diff 스왑 12시간 넘게 미완 — 중단"; exit 1; }
  sleep 120
done
log "GAN·Diff 스왑 종료 — 채점"
cd $R
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_fvx.py test >> $R/logs/score_fvx_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_fvx_test.log | tail -1)"
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_fvx.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
wait
for m in $MODELS; do [ -f $D/swap_$m.csv ] || { log "채점 산출 없음: swap_$m.csv — 중단"; exit 1; }; done
mkdir -p $C6/fv_all
PYTHONNOUSERSITE=1 $PY -I $C6/build_metrics.py $(tr '\n' ',' < $R/ids_main.txt | sed 's/,$//') $C6/fv_all/metrics.json fs12,fx010,fv010 >> $LOG 2>&1
( cd $C6 && $CPY make_tables.py $C6/fv_all "검증 6장 — FaceShield ε12 · FLUX+r50 τid .05 (FX010) · FLUX 단독 (FV010)" ) >> $LOG 2>&1 || { log "표 실패"; exit 1; }
log "표 완료 — 메일"
cat $C6/fv_all/table3_ism_cidr.md $C6/fv_all/table4_arc_vgg.md $C6/fv_all/table1_quality.md > $R/logs/mail_ext_body.txt
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] FLUX VAE 단독(신원 항 끔) τ0.10 — 9모델 전이 표" $R/logs/mail_ext_body.txt $C6/fv_all/table3_ism_cidr.png $C6/fv_all/table4_arc_vgg.png >> $R/logs/mail.log 2>&1
log "=== 확장 체인 종료 ==="
