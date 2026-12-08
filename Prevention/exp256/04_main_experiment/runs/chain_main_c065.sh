#!/bin/bash
# 메인 실험 main_c065 (τ_vae=τ_id=0.65, original C&W, 평가셋 200쌍 = 홀드아웃 148 + 보충 52)
#   보충 쌍 비교군 보호본(GPU1) -> 비교군 스왑(Blackwell, 백그라운드)
#   체크리스트 -> 파일럿(튜닝 2장, run_cells) -> 판정 -> 본 체크리스트
#   -> 보호본(run_pool: 로컬 GPU 2장 + 빈 Blackwell) -> 메일
#   -> 스왑(DiT 4종, clean 재현성 포함) -> 채점(score_main) -> 메일
# 실행: setsid nohup bash runs/chain_main_c065.sh > /dev/null 2>&1 < /dev/null &
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
CFG=$E/runs/main_c065/config.json
L=$E/runs/chain_main_c065.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
mail () { $PY $E/tools/notify_mail.py "$1" - >> "$L" 2>&1; }
OUT=$($PY -c "import json;print(json.load(open('$CFG'))['out_root'])")
MODELS=$($PY -c "import json;print(' '.join(json.load(open('$CFG'))['swap_models']))")

log "=== [main_c065] 보충 쌍 비교군 보호본 (GPU1) ==="
if ! bash $E/runs/build_extra_baselines.sh prot 1 >> "$L" 2>&1; then
  { echo "보충 쌍 비교군 보호본이 끝나지 않았습니다."; echo; tail -30 $E/logs/extra_baselines.log; } \
    | mail "[중단] exp256 main_c065 보충 비교군 보호본"; exit 1
fi
log "[main_c065] 비교군 스왑을 백그라운드로 시작 (Blackwell, flock 직렬화)"
setsid nohup bash $E/runs/build_extra_baselines.sh swap > /dev/null 2>&1 < /dev/null &
BASE_SWAP_PID=$!

log "=== [main_c065] 파일럿 체크리스트 ==="
if ! $PY $E/preflight.py "$CFG" pilot >> "$L" 2>&1; then
  { echo "파일럿 체크리스트 불통과."; echo; tail -40 "$L"; } | mail "[중단] exp256 main_c065 파일럿 체크리스트"; exit 1
fi
$PY $E/run_cells.py "$CFG" pilot >> "$L" 2>&1
if ! $PY $E/pilot_report.py "$CFG" >> "$L" 2>&1; then
  { echo "파일럿 불통과. 본 실험을 실행하지 않았습니다."; echo;
    sed -n '/| 기준/,$p' $(ls -t $E/runs/main_c065/pilot_report_*.md | head -1); } \
    | mail "[중단] exp256 main_c065 파일럿 불통과"; exit 1
fi
log "[main_c065] 파일럿 통과 -> 본 체크리스트"
if ! $PY $E/preflight.py "$CFG" main >> "$L" 2>&1; then
  { echo "본 실험 체크리스트 불통과."; echo; tail -40 "$L"; } | mail "[중단] exp256 main_c065 본 체크리스트"; exit 1
fi

# ── 보호본: 풀 러너를 감시 루프로 (DONE 이 날 때까지 최대 6회) ─────────────
log "[main_c065] 보호본 생성 시작 (평가셋 200장)"
N=0
while [ ! -f "$OUT/main/DONE" ]; do
  N=$((N+1)); [ "$N" -gt 6 ] && { log "풀 러너 재시작 6회 초과 — 중단"; break; }
  $PY $E/run_pool.py "$CFG" main >> "$OUT/main/pool_stdout.log" 2>&1
  [ -f "$OUT/main/DONE" ] || { log "풀 러너 종료, DONE 없음 — 60초 후 재시작 #$N"; sleep 60; }
done
if [ ! -f "$OUT/main/DONE" ]; then
  { echo "보호본 생성이 끝나지 않았습니다."; echo; tail -40 "$OUT/main/run.log"; } \
    | mail "[중단] exp256 main_c065 보호본 미완"; exit 1
fi
{ echo "main_c065 보호본 200장 완료 ($(cat $OUT/main/DONE)). 스왑으로 넘어갑니다."; echo;
  tail -5 "$OUT/main/run.log"; } | mail "[exp256] main_c065 보호본 완료"

# ── 스왑: 원격 /tmp 러너가 지워졌으면 로컬 백업으로 복구 ────────────────────
for f in klein_swap_pair.py qwen_batch_lora_pair.py pairs_util.py; do
  want=$(md5sum $E/tools/remote_swap/$f | cut -d' ' -f1)
  got=$(ssh -p 2222 deepfake@BLACKWELL_HOST "md5sum /tmp/$f 2>/dev/null | cut -d' ' -f1")
  if [ "$want" != "$got" ]; then
    rsync -a -e "ssh -p 2222" $E/tools/remote_swap/$f deepfake@BLACKWELL_HOST:/tmp/$f
    log "원격 /tmp/$f 복구 (백업에서)"
  fi
done
for m in $MODELS; do
  log "=== [스왑] $m — clean + c065, 200장 ==="
  $PY $E/run_cidr_cells.py "$CFG" main "$m" >> "$L" 2>&1 || log "[스왑] $m 일부 실패"
done

# ── 비교군 스왑(보충 쌍) 완료 대기 — 표의 n 이 조건마다 같아야 한다 ─────────
while kill -0 $BASE_SWAP_PID 2>/dev/null; do sleep 300; done
if [ ! -f $E/.extra/SWAP_DONE ]; then
  { echo "보충 쌍 비교군 스왑이 끝나지 않았습니다. 채점은 하지만 비교군 n 이 200 보다 작을 수 있습니다."; echo;
    tail -30 $E/logs/extra_baselines.log; } | mail "[주의] exp256 main_c065 보충 비교군 스왑 미완"
fi

# ── 채점 ───────────────────────────────────────────────────────────────────
log "=== [채점] score_main ==="
$PY $E/score_main.py "$CFG" --fid > $E/runs/main_c065/score_main.txt 2>&1
{ echo "main_c065 메인 실험이 끝났습니다 (평가셋 200쌍, DiT 4종)."; echo;
  cat $E/results/main_c065_summary.md 2>/dev/null || tail -60 $E/runs/main_c065/score_main.txt; } \
  | mail "[exp256] main_c065 메인 실험 완료"
log "=========== 체인 종료 ==========="
