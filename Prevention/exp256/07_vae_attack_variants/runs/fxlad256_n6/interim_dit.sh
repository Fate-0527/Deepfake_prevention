#!/bin/bash
# fxlad256_n6 중간 지표 — after_fl.sh 가 DiT 그리드를 낸 뒤('중간 메일' 기록), GAN·Diff 를 기다리지 않고
# 보호본(①)과 DiT 3모델(klein9b·klein4b·qwen2511)의 ②③④ 를 먼저 채점해 results/fxlad256_n6_dit.md 로 낸다.
# 최종 채점(after_fl.sh → results/fxlad256_n6/)과 출력 폴더가 달라 겹치지 않는다. 채점기·요약기는 같은 파일(score_fl.py·summarize_fl.py).
set -u
E=/data2/deepfake/exp256; R=$E/runs/fxlad256_n6; RES=$E/results; D=$RES/fxlad256_n6_dit
PY=/data2/cache/pipeline/envs/frscore/bin/python; MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
LOG=$R/logs/interim_dit.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
log "=== 중간 지표 대기 (PID $$) ==="
until grep -q "중간 메일" $R/logs/after_fl.log 2>/dev/null; do
  grep -qE "멈춤|중단|실패" $R/logs/after_fl.log 2>/dev/null && { log "후속 체인 실패 기록 — 멈춤"; exit 1; }
  sleep 60; done
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_fl.py prot $D/prot.csv >> $R/logs/interim_score.log 2>&1 &
for m in klein9b klein4b qwen2511; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_fl.py swap $D/swap_$m.csv $m >> $R/logs/interim_score.log 2>&1 &
done
wait
$PY -I summarize_fl.py $RES/fxlad256_n6_dit.md $D klein9b,klein4b,qwen2511 >> $LOG 2>&1 || { log "요약 실패 — logs/interim_dit.log"; exit 1; }
log "중간 요약 완료 — 메일"
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] FLUX.2 VAE τ 사다리 6장 — DiT 지표(중간)" $RES/fxlad256_n6_dit.md >> $R/logs/mail.log 2>&1
log "=== 중간 지표 종료 ==="
