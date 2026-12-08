#!/bin/bash
# qxlad256_n6 — 공격 DONE 뒤: DiT 스왑(Blackwell, run_cidr_cells: qwen2511 → qwen2509 → klein9b → klein4b, clean 포함)
# → 그리드(장 행 + Qwen/FLUX 비교 행) → 채점(score_qx, CPU) → 요약(summarize_qx, FX010 대비) → 메일.
# fxlad256_n6/after_fl.sh 를 고친 복사본. GAN·Diff 없음. 출력이 이미 있으면 각 스크립트가 거부한다(덮어쓰기 없음).
set -u
E=/data2/deepfake/exp256; R=$E/runs/qxlad256_n6; CFG=$R/config.json; RES=$E/results; D=$RES/qxlad256_n6
PY=/data2/cache/pipeline/envs/frscore/bin/python
MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
DIT="qwen2511 qwen2509 klein9b klein4b"
LOG=$R/logs/after_qx.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
bw_busy () { ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST 'nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l' </dev/null 2>/dev/null; }
jpegs () { mkdir -p $2; $PY -I -c "
import sys, os
from PIL import Image
for p in sys.argv[2:]:
    im = Image.open(p).convert('RGB'); im = im.resize((im.width * 3 // 4, im.height * 3 // 4), Image.LANCZOS)
    im.save(os.path.join(sys.argv[1], os.path.basename(p)[:-4] + '.jpg'), quality=82)
" "$2" "${@:3}"; }
log "=== 후속 체인 대기 (PID $$) — out/main/DONE ==="
LP=$(cat $R/out/main/launcher.pid)
until [ -f $R/out/main/DONE ]; do
  if ! kill -0 "$LP" 2>/dev/null; then sleep 20; [ -f $R/out/main/DONE ] && break
    log "공격 러너(PID $LP)가 DONE 없이 종료 — 멈춤 (out/main/run.log 확인)"; exit 1; fi
  sleep 60
done
log "공격 DONE"
for m in $DIT; do
  until [ "$(bw_busy)" = "0" ]; do log "Blackwell 사용 중 — 5분 뒤 재확인"; sleep 300; done
  t0=$(date +%s)
  PYTHONNOUSERSITE=1 $PY $E/run_cidr_cells.py $CFG main $m >> $LOG 2>&1
  log "$m 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/$m/*/*.png 2>/dev/null | wc -l)개 (2조건 × 6장 = 12)"
done
# ── 그리드 ─────────────────────────────────────────────────────────────────
$PY -I $E/tools/make_grid5.py --preset runlocal --run qxlad256_n6 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows image --models qwen2511,qwen2509,klein9b,klein4b --conds "QX010:Qwen VAE τ_vae 0.10" --out $R/grids/dit >> $R/logs/grid.log 2>&1 \
  || { log "그리드(장 행) 실패"; exit 1; }
$PY -I $E/tools/make_grid5.py --preset runlocal --run qxlad256_n6 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
  --ids $R/ids_main.txt --rows cond --models qwen2511,klein9b,klein4b --conds "QX010:Qwen VAE τ0.10,FX010:FLUX VAE τ0.10" \
  --prot-override 'FX010={E}/runs/fxlad256_n6/out/main/{cond}/{id}.png' --swap-override 'FX010={E}/runs/fxlad256_n6/swaps/{model}/{cond}/{id}.png' \
  --out $R/grids/cmp --tag qxfx >> $R/logs/grid.log 2>&1 || { log "그리드(비교 행) 실패"; exit 1; }
log "그리드 $(ls $R/grids/*/*.png | wc -l)장 — 채점 시작"
# ── 채점 (CPU) ─────────────────────────────────────────────────────────────
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_qx.py test >> $R/logs/score_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_test.log | tail -1) (logs/score_test.log)"
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_qx.py prot $D/prot.csv >> $R/logs/score_prot.log 2>&1 &
for m in $DIT; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_qx.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
wait
for f in prot $(for m in $DIT; do echo swap_$m; done); do [ -f $D/$f.csv ] || { log "채점 산출 없음: $f.csv — 중단"; exit 1; }; done
$PY -I summarize_qx.py $RES/qxlad256_n6.md >> $LOG 2>&1 || { log "요약 실패"; exit 1; }
log "요약 완료 — 메일"
jpegs x $R/grids/mail $R/grids/dit/grid5_qwen2511_QX010.png $R/grids/dit/grid5_qwen2509_QX010.png $R/grids/dit/grid5_klein9b_QX010.png
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] Qwen VAE τ0.10 6장 — FLUX τ0.10 대비 지표·그리드" $RES/qxlad256_n6.md $R/grids/mail/*.jpg >> $R/logs/mail.log 2>&1
log "=== 후속 체인 종료 ==="
