#!/bin/bash
# t5fill256 — fxid256_n6 DiT 단계가 끝나면(Blackwell 순서) qwen2509·klein4b 를 T5 보호본(V035_I005) 20장 + clean 으로 합성 → 채점(score_t5f)
# → 20장 × 10모델 표(cmp7_t5_n20: FaceShield ε12 · Bounded CW-8 · Original CW τ.35/.05) → 메일. 출력이 이미 있으면 각 스크립트가 거부한다.
set -u
E=/data2/deepfake/exp256; R=$E/runs/t5fill256; CFG=$R/config.json; D=$E/results/t5fill256; C7=$E/results/cmp7_t5_n20
PY=/data2/cache/pipeline/envs/frscore/bin/python; MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
CPY=/home/deepfake/miniforge3/envs/comfy/bin/python
LOG=$R/logs/after_t5f.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
bw_busy () { ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST 'nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l' </dev/null 2>/dev/null; }
log "=== 대기 (PID $$) — fxid256_n6 'DiT 끝' ==="
until grep -qE "\] DiT 끝$|후속 체인 종료|— 멈춤|— 중단$" $E/runs/fxid256_n6/logs/after_fi.log 2>/dev/null; do sleep 120; done
for m in qwen2509 klein4b; do
  until [ "$(bw_busy)" = "0" ]; do log "Blackwell 사용 중 — 5분 뒤 재확인"; sleep 300; done
  t0=$(date +%s); PYTHONNOUSERSITE=1 $PY $E/run_cidr_cells.py $CFG main $m >> $LOG 2>&1
  log "$m 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/$m/*/*.png 2>/dev/null | wc -l)개 (2조건 × 20장 = 40)"
done
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_t5f.py test >> $R/logs/score_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_test.log | tail -1)"
for m in qwen2509 klein4b; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_t5f.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
wait
for m in qwen2509 klein4b; do [ -f $D/swap_$m.csv ] || { log "채점 산출 없음: swap_$m.csv — 중단"; exit 1; }; done
mkdir -p $C7/n20
PYTHONNOUSERSITE=1 $PY -I $C7/build_metrics.py $(tr '\n' ',' < $R/ids_main.txt | sed 's/,$//') $C7/n20/metrics.json fs12,cw8,t5 >> $LOG 2>&1
( cd $C7 && $CPY make_tables.py $C7/n20 "검증 20장 (T5 이미지) — 10모델" ) >> $LOG 2>&1 || { log "표 실패"; exit 1; }
cat $C7/n20/table1_quality.md $C7/n20/table2_psnr_ssim.md $C7/n20/table3_ism_cidr.md $C7/n20/table4_arc_vgg.md > $R/logs/mail_body.txt
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] Original CW Qwen VAE τ.35/.05 — 20장 × 10모델 표 (FaceShield ε12 · Bounded CW-8 대비)" $R/logs/mail_body.txt $C7/n20/table3_ism_cidr.png $C7/n20/table4_arc_vgg.png >> $R/logs/mail.log 2>&1
log "=== 종료 ==="
